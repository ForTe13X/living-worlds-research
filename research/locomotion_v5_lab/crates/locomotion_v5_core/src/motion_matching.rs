//! Holden-Style Feature-Space 8-Way Motion Matching + Critically-Damped C1 Inertialization
//! (Dead Blending) + World-Space Foot-Contact Lock + 1,000-Resident Batch Benchmark.

use crate::gait_solver::{
    arc_displacement, clinical_knee_flex_deg, clinical_mtp_toe_deg, eval_3rocker_landmarks,
    leg_reach, rigidly_align_foot_to_ankle, solve_rigid_leg_ik, FootRockerPhase, GaitFrame,
    GaitRigParams, LivingGaitSolver, SteeringSample,
};
use crate::math::{
    clamp, lerp, min_jerk_window, wrap_angle_deg, wrap_angle_rad, CriticallyDampedOffset,
    CriticallyDampedTracker, OffsetStep, SecondOrderPendulum, Vec3,
};
use std::f64::consts::PI;
use std::time::Instant;

/// Compact Holden feature vector dimensionality:
/// 3 future trajectory samples (20/40/60 ticks: dx, dz, fx, fz = 12)
/// + L/R foot local pos (6) + L/R foot local vel (6) + hip local vel (3) = 27.
pub const FEATURE_DIM: usize = 27;

/// Number of scalar pose channels inertialized by C1 critically-damped Dead Blending:
/// 3 pelvis local pos + 31 joint angles + 6 local L/R ankle positions = 40.
const POSE_DOF_COUNT: usize = 40;

/// A single locomotion clip stored in character-local coordinates for fast Motion Matching.
#[derive(Debug, Clone)]
pub struct MotionClip {
    pub name: &'static str,
    pub fps: f64,
    pub looping: bool,
    pub frames: Vec<GaitFrame>,
    /// Per-frame local root displacement delta `(dx_local, dz_local, dyaw_rad)` to next frame.
    pub root_deltas: Vec<(f64, f64, f64)>,
}

impl MotionClip {
    /// The database stores fixed-duration samples. A moving clip may end
    /// partway through a stride, so replay its last complete cycle.
    fn loop_start(&self) -> usize {
        let n = self.frames.len();
        if !self.looping || n < 2 {
            return 0;
        }
        let step = (self.frames[n - 1].phase_l - self.frames[n - 2].phase_l).rem_euclid(1.0);
        if step <= 0.0 {
            return 0;
        }
        n.saturating_sub((1.0 / step).round() as usize)
    }

    /// Match actions to intent before comparing poses. A slow straight
    /// walk can otherwise alternate between the tails of two strafes.
    fn supports_motion(&self, query: &MotionQuery, moving: bool, starting: bool) -> bool {
        let turn = query.desired_yaw_rate_rad_s.abs();
        if self.looping {
            // Looping clips in this bank have constant authored steering.
            let (side, _, yaw) = self.root_deltas[0];
            return moving
                && self.frames[0].walk_weight > 0.0
                && (side.abs() * self.fps <= 0.15 || query.desired_lat_mps.abs() >= 0.15)
                && (yaw.abs() * self.fps <= 0.20 || turn >= 0.20);
        }
        // Classify one-shot clips by their start/end support, independent of names.
        if self.frames.last().is_some_and(|f| f.walk_weight < 0.05) {
            return !moving;
        }
        if self.frames[0].walk_weight < 0.05 {
            return moving && starting;
        }
        // Reserve the lunge and pivot for a burst or a tight turn.
        moving && (query.desired_speed_mps.hypot(query.desired_lat_mps) > 1.15 || turn > 1.50)
    }
}

/// 16-frame AABB acceleration block (Holden 2020) for sub-microsecond nearest-neighbor pruning.
#[derive(Debug, Clone)]
struct FeatureBlock {
    start_idx: usize,
    end_idx: usize,
    min_f: [f64; FEATURE_DIM],
    max_f: [f64; FEATURE_DIM],
}

/// Flattened, normalized 8-way Motion Matching database.
#[derive(Debug, Clone)]
pub struct MotionDatabase {
    pub rig: GaitRigParams,
    pub fps: f64,
    pub clips: Vec<MotionClip>,
    /// Flat mapping from global database frame index -> `(clip_idx, local_frame_idx)`.
    pub frame_index: Vec<(usize, usize)>,
    /// Normalized weighted feature vectors (`frame_index.len()` entries).
    pub norm_features: Vec<[f64; FEATURE_DIM]>,
    pub feat_mean: [f64; FEATURE_DIM],
    pub feat_inv_std: [f64; FEATURE_DIM],
    pub feat_weights: [f64; FEATURE_DIM],
    blocks: Vec<Vec<FeatureBlock>>,
    clip_starts: Vec<usize>,
}

impl MotionDatabase {
    /// Build the full deterministic 14-clip 8-directional locomotion database at `60 fps`.
    pub fn build_default_8way(rig: GaitRigParams) -> Self {
        let fps = 60.0;
        type ClipSpec = (
            &'static str,
            usize,
            bool,
            Box<dyn Fn(usize, usize) -> SteeringSample>,
        );
        let clip_specs: Vec<ClipSpec> = vec![
            (
                "idle",
                90,
                true,
                Box::new(|_, _| SteeringSample {
                    walk_weight: 0.0,
                    speed_scale: 0.0,
                    ..Default::default()
                }),
            ),
            (
                "start_walk",
                96,
                false,
                Box::new(|f, _| {
                    let t = (f as f64) / 60.0;
                    // 200 ms anticipation lateral CoM shift before first swing lift!
                    let ant =
                        min_jerk_window(t, 0.0, 0.20) * (1.0 - min_jerk_window(t, 0.22, 0.40));
                    let w = min_jerk_window(t, 0.18, 0.45);
                    SteeringSample {
                        walk_weight: w,
                        speed_scale: 0.95,
                        anticipation_shift: ant,
                        ..Default::default()
                    }
                }),
            ),
            (
                "walk_fwd",
                140,
                true,
                Box::new(|_, _| SteeringSample {
                    walk_weight: 1.0,
                    speed_scale: 1.0,
                    ..Default::default()
                }),
            ),
            (
                "walk_diag_fl",
                140,
                true,
                Box::new(|_, _| SteeringSample {
                    walk_weight: 1.0,
                    speed_scale: 0.95,
                    lateral_speed_mps: 0.52,
                    ..Default::default()
                }),
            ),
            (
                "walk_diag_fr",
                140,
                true,
                Box::new(|_, _| SteeringSample {
                    walk_weight: 1.0,
                    speed_scale: 0.95,
                    lateral_speed_mps: -0.52,
                    ..Default::default()
                }),
            ),
            (
                "strafe_l",
                120,
                true,
                Box::new(|_, _| SteeringSample {
                    walk_weight: 0.90,
                    speed_scale: 0.65,
                    lateral_speed_mps: 0.48,
                    ..Default::default()
                }),
            ),
            (
                "strafe_r",
                120,
                true,
                Box::new(|_, _| SteeringSample {
                    walk_weight: 0.90,
                    speed_scale: 0.65,
                    lateral_speed_mps: -0.48,
                    ..Default::default()
                }),
            ),
            (
                "turn_l_45",
                120,
                true,
                Box::new(|_, _| SteeringSample {
                    walk_weight: 1.0,
                    speed_scale: 0.95,
                    yaw_rate_rad_s: 0.58,
                    ..Default::default()
                }),
            ),
            (
                "turn_l_90",
                120,
                true,
                Box::new(|_, _| SteeringSample {
                    walk_weight: 1.0,
                    speed_scale: 0.90,
                    yaw_rate_rad_s: 1.15,
                    ..Default::default()
                }),
            ),
            (
                "turn_r_45",
                120,
                true,
                Box::new(|_, _| SteeringSample {
                    walk_weight: 1.0,
                    speed_scale: 0.95,
                    yaw_rate_rad_s: -0.58,
                    ..Default::default()
                }),
            ),
            (
                "turn_r_90",
                120,
                true,
                Box::new(|_, _| SteeringSample {
                    walk_weight: 1.0,
                    speed_scale: 0.90,
                    yaw_rate_rad_s: -1.15,
                    ..Default::default()
                }),
            ),
            (
                "pivot_180",
                110,
                false,
                Box::new(|f, n| {
                    let u = (f as f64) / (n.max(1) as f64);
                    // Crisp 180-degree martial pivot over ~0.85s then stride out
                    let pivot_env =
                        min_jerk_window(u, 0.08, 0.25) * (1.0 - min_jerk_window(u, 0.58, 0.78));
                    // A quintic ramp integrates to half its duration.
                    let duration = n as f64 / 60.0;
                    let area = duration * ((0.58 + 0.78) - (0.08 + 0.25)) * 0.5;
                    let yaw_rate = PI * pivot_env / area;
                    let spd = lerp(0.85, 0.45, pivot_env);
                    SteeringSample {
                        walk_weight: 0.95,
                        speed_scale: spd,
                        yaw_rate_rad_s: yaw_rate,
                        ..Default::default()
                    }
                }),
            ),
            (
                "stop_settle",
                100,
                false,
                Box::new(|f, _| {
                    let t = (f as f64) / 60.0;
                    let w = 1.0 - min_jerk_window(t, 0.15, 0.75);
                    SteeringSample {
                        walk_weight: w,
                        speed_scale: 0.90,
                        ..Default::default()
                    }
                }),
            ),
            (
                "wuxia_approach_lunge",
                120,
                false,
                Box::new(|f, n| {
                    let u = (f as f64) / (n.max(1) as f64);
                    let surge = 1.0 + 0.08 * (PI * u).sin();
                    SteeringSample {
                        walk_weight: 1.0,
                        speed_scale: surge,
                        ..Default::default()
                    }
                }),
            ),
        ];

        let mut clips = Vec::with_capacity(clip_specs.len());
        for (name, len, looping, steer_fn) in clip_specs {
            // Warm up steady loops so pendulums/trackers start in periodic equilibrium!
            let warmup = if looping && name != "idle" { 68 } else { 0 };
            let mut solver = LivingGaitSolver::new(rig, fps, Vec3::ZERO, 0.0, 0.0);
            if warmup > 0
                || name == "stop_settle"
                || name == "pivot_180"
                || name == "wuxia_approach_lunge"
            {
                solver.snap_mid_stride_feet();
            }
            for w_i in 0..warmup {
                let s = steer_fn(w_i, len);
                solver.step(w_i + 1, s);
            }
            let mut frames = Vec::with_capacity(len);
            for i in 0..len {
                let s = steer_fn(i, len);
                let fr = solver.step(i + 1, s);
                frames.push(fr);
            }
            // Compute local root deltas per frame
            let mut root_deltas = Vec::with_capacity(len);
            for i in 0..len {
                let next_i = if i + 1 < len { i + 1 } else { i };
                let cur = &frames[i];
                let nxt = &frames[next_i];
                let yaw = cur.root_yaw_deg.to_radians();
                let fwd = Vec3::new(yaw.sin(), 0.0, yaw.cos());
                let left = Vec3::new(yaw.cos(), 0.0, -yaw.sin());
                let dp = nxt.root_pos.sub(cur.root_pos);
                let dyaw = wrap_angle_rad(nxt.root_yaw_deg.to_radians() - yaw);
                root_deltas.push((dp.dot(left), dp.dot(fwd), dyaw));
            }
            // Preserve terminal velocity. Clamping a moving clip to its
            // last position makes the search mistake its tail for a stop.
            // A true settle already has a final delta of zero.
            if len > 1 {
                root_deltas[len - 1] = root_deltas[len - 2];
            }
            clips.push(MotionClip {
                name,
                fps,
                looping,
                frames,
                root_deltas,
            });
        }

        // Extract raw 27-D Holden feature vectors across all searchable frames
        let mut frame_index = Vec::new();
        let mut clip_starts = Vec::with_capacity(clips.len());
        let mut raw_features = Vec::new();
        for (ci, clip) in clips.iter().enumerate() {
            clip_starts.push(frame_index.len());
            let n = clip.frames.len();
            // Leave headroom for future trajectory unless looping
            let searchable = if clip.looping {
                n
            } else {
                n.saturating_sub(12).max(1)
            };
            for fi in 0..searchable {
                let feat = extract_clip_feature(clip, fi);
                frame_index.push((ci, fi));
                raw_features.push(feat);
            }
        }

        // Compute feature mean, std, and Holden-style feature weights (trajectory prioritized slightly higher!)
        let count = raw_features.len().max(1) as f64;
        let mut feat_mean = [0.0; FEATURE_DIM];
        for f in &raw_features {
            for d in 0..FEATURE_DIM {
                feat_mean[d] += f[d];
            }
        }
        for m in &mut feat_mean {
            *m /= count;
        }
        let mut feat_var = [0.0; FEATURE_DIM];
        for f in &raw_features {
            for d in 0..FEATURE_DIM {
                let diff = f[d] - feat_mean[d];
                feat_var[d] += diff * diff;
            }
        }
        let mut feat_inv_std = [1.0; FEATURE_DIM];
        for d in 0..FEATURE_DIM {
            let std = (feat_var[d] / count).sqrt().max(0.05);
            feat_inv_std[d] = 1.0 / std;
        }

        // Holden weights: future pos/facing [0..12] strong, foot pos [12..18] moderate, foot vel [18..24] + hip vel [24..27]
        let mut feat_weights = [1.0; FEATURE_DIM];
        for (d, w) in feat_weights.iter_mut().enumerate().take(12) {
            *w = if d % 4 < 2 { 1.45 } else { 1.25 };
        }
        for w in &mut feat_weights[12..18] {
            *w = 0.85;
        }
        for w in &mut feat_weights[18..24] {
            *w = 0.55;
        }
        for w in &mut feat_weights[24..27] {
            *w = 1.15;
        }

        let mut norm_features = Vec::with_capacity(raw_features.len());
        for f in &raw_features {
            norm_features.push(normalize_feature(
                f,
                &feat_mean,
                &feat_inv_std,
                &feat_weights,
            ));
        }

        // Build 16-frame AABB acceleration blocks for fast search pruning
        let block_size = 16;
        // Keep each block inside one clip. Motion intent can reject a
        // complete clip before visiting any feature vectors or pose data.
        let mut blocks = Vec::with_capacity(clips.len());
        for (ci, &first) in clip_starts.iter().enumerate() {
            let last = clip_starts
                .get(ci + 1)
                .copied()
                .unwrap_or(norm_features.len());
            let mut clip_blocks = Vec::new();
            for start in (first..last).step_by(block_size) {
                let end = (start + block_size).min(last);
                let mut min_f = [f64::INFINITY; FEATURE_DIM];
                let mut max_f = [f64::NEG_INFINITY; FEATURE_DIM];
                for feat in &norm_features[start..end] {
                    for d in 0..FEATURE_DIM {
                        min_f[d] = min_f[d].min(feat[d]);
                        max_f[d] = max_f[d].max(feat[d]);
                    }
                }
                clip_blocks.push(FeatureBlock {
                    start_idx: start,
                    end_idx: end,
                    min_f,
                    max_f,
                });
            }
            blocks.push(clip_blocks);
        }

        Self {
            rig,
            fps,
            clips,
            frame_index,
            norm_features,
            feat_mean,
            feat_inv_std,
            feat_weights,
            blocks,
            clip_starts,
        }
    }

    /// Normalize a raw 27-D query feature vector into weighted database space.
    #[inline]
    pub fn normalize_query(&self, raw: &[f64; FEATURE_DIM]) -> [f64; FEATURE_DIM] {
        normalize_feature(raw, &self.feat_mean, &self.feat_inv_std, &self.feat_weights)
    }

    // Each clip contributes a contiguous prefix. Non-looping clips retain
    // the final twelve poses for playback only, outside the search index.
    fn feature_index(&self, clip: usize, frame: usize) -> Option<usize> {
        let i = self.clip_starts[clip] + frame;
        (self.frame_index.get(i) == Some(&(clip, frame))).then_some(i)
    }

    /// With no valid continuation, this is an unbiased nearest-neighbor query.
    /// Otherwise the current indexed pose receives a 12% cost discount.
    pub fn search(
        &self,
        norm_query: &[f64; FEATURE_DIM],
        cur_global_idx: Option<usize>,
    ) -> (usize, f64) {
        self.search_filtered(norm_query, cur_global_idx, |_| true, |_| true)
            .expect("a finite query must have a nearest pose in a nonempty database")
    }

    fn search_filtered(
        &self,
        norm_query: &[f64; FEATURE_DIM],
        cur_global_idx: Option<usize>,
        clip_allowed: impl Fn(usize) -> bool,
        pose_allowed: impl Fn(usize) -> bool,
    ) -> Option<(usize, f64)> {
        let continuation = cur_global_idx.filter(|&index| index < self.norm_features.len());
        let mut best_idx = continuation.unwrap_or(0);
        let mut best_cost = continuation.map_or(f64::INFINITY, |i| {
            squared_dist(norm_query, &self.norm_features[i]) * 0.88
        });

        for (ci, blocks) in self.blocks.iter().enumerate() {
            if !clip_allowed(ci) {
                continue;
            }
            for blk in blocks {
                // Lower-bound squared distance from query to block AABB
                let mut lb = 0.0;
                for (d, &q) in norm_query.iter().enumerate() {
                    if q < blk.min_f[d] {
                        let diff = blk.min_f[d] - q;
                        lb += diff * diff;
                    } else if q > blk.max_f[d] {
                        let diff = q - blk.max_f[d];
                        lb += diff * diff;
                    }
                    if lb >= best_cost {
                        break;
                    }
                }
                if lb >= best_cost {
                    continue;
                }
                for idx in blk.start_idx..blk.end_idx {
                    let cost = squared_dist(norm_query, &self.norm_features[idx]);
                    if cost < best_cost && pose_allowed(idx) {
                        best_cost = cost;
                        best_idx = idx;
                    }
                }
            }
        }
        best_cost.is_finite().then_some((best_idx, best_cost))
    }
}

#[inline]
fn normalize_feature(
    raw: &[f64; FEATURE_DIM],
    mean: &[f64; FEATURE_DIM],
    inv_std: &[f64; FEATURE_DIM],
    weights: &[f64; FEATURE_DIM],
) -> [f64; FEATURE_DIM] {
    let mut out = [0.0; FEATURE_DIM];
    for d in 0..FEATURE_DIM {
        out[d] = (raw[d] - mean[d]) * inv_std[d] * weights[d];
    }
    out
}

#[inline]
fn squared_dist(a: &[f64; FEATURE_DIM], b: &[f64; FEATURE_DIM]) -> f64 {
    let mut s = 0.0;
    for d in 0..FEATURE_DIM {
        let diff = a[d] - b[d];
        s += diff * diff;
    }
    s
}

/// Transform world vector into character-local frame (Y-up, +Z forward, +X left).
#[inline]
fn world_to_local_xz(origin: Vec3, yaw_rad: f64, pt: Vec3) -> Vec3 {
    let rel = pt.sub(origin);
    let fwd = Vec3::new(yaw_rad.sin(), 0.0, yaw_rad.cos());
    let left = Vec3::new(yaw_rad.cos(), 0.0, -yaw_rad.sin());
    Vec3::new(rel.dot(left), rel.y, rel.dot(fwd))
}

// Use a forward difference at frame zero. The end of a looping clip
// lives in a different world-space position after travelling a full cycle.
fn velocity_samples(clip: &MotionClip, fi: usize) -> (&GaitFrame, &GaitFrame) {
    let a = fi.saturating_sub(1);
    (
        &clip.frames[a],
        &clip.frames[(a + 1).min(clip.frames.len() - 1)],
    )
}

fn extract_clip_feature(clip: &MotionClip, fi: usize) -> [f64; FEATURE_DIM] {
    let n = clip.frames.len();
    let loop_start = clip.loop_start();
    let cur = &clip.frames[fi];
    let yaw = cur.root_yaw_deg.to_radians();
    let mut feat = [0.0; FEATURE_DIM];

    // Integrate once for the three horizons. Moving loops replay a full
    // stride, other clips continue at their terminal velocity.
    let (mut dx, mut dz, mut dyaw) = (0.0, 0.0, 0.0_f64);
    for k in 0..3 {
        for t in fi + k * 20..fi + (k + 1) * 20 {
            let idx = if t < n {
                t
            } else if clip.looping {
                loop_start + (t - n) % (n - loop_start)
            } else {
                n - 1
            };
            let (lx, lz, ly) = clip.root_deltas[idx];
            let (s, c) = dyaw.sin_cos();
            dx += lx * c + lz * s;
            dz += -lx * s + lz * c;
            dyaw += ly;
        }
        let base = k * 4;
        feat[base] = dx;
        feat[base + 1] = dz;
        feat[base + 2] = dyaw.sin();
        feat[base + 3] = dyaw.cos();
    }

    // 2. Current L/R foot local positions
    let l_loc = world_to_local_xz(cur.root_pos, yaw, cur.l_ankle_pos);
    let r_loc = world_to_local_xz(cur.root_pos, yaw, cur.r_ankle_pos);
    feat[12] = l_loc.x;
    feat[13] = l_loc.y;
    feat[14] = l_loc.z;
    feat[15] = r_loc.x;
    feat[16] = r_loc.y;
    feat[17] = r_loc.z;

    // 3. Current L/R foot local velocities + hip local velocity
    let (prv, now) = velocity_samples(clip, fi);
    let lv_w = now.l_ankle_pos.sub(prv.l_ankle_pos).scale(clip.fps);
    let rv_w = now.r_ankle_pos.sub(prv.r_ankle_pos).scale(clip.fps);
    let hv_w = now.pelvis_pos.sub(prv.pelvis_pos).scale(clip.fps);
    let l_vel = world_to_local_xz(Vec3::ZERO, yaw, lv_w);
    let r_vel = world_to_local_xz(Vec3::ZERO, yaw, rv_w);
    let h_vel = world_to_local_xz(Vec3::ZERO, yaw, hv_w);

    feat[18] = l_vel.x;
    feat[19] = l_vel.y;
    feat[20] = l_vel.z;
    feat[21] = r_vel.x;
    feat[22] = r_vel.y;
    feat[23] = r_vel.z;
    feat[24] = h_vel.x;
    feat[25] = h_vel.y;
    feat[26] = h_vel.z;

    feat
}

/// Desired future steering query for runtime 8-way Motion Matching.
#[derive(Debug, Clone, Copy)]
pub struct MotionQuery {
    /// Desired future local `(dx, dz, facing_sin, facing_cos)` at +20, +40, +60 ticks.
    pub future_traj: [[f64; 4]; 3],
    pub desired_speed_mps: f64,
    pub desired_lat_mps: f64,
    pub desired_yaw_rate_rad_s: f64,
}

/// Preserve the supporting foot and advance by at most about two frames
/// of a normal stride. Idle poses have no meaningful stride phase.
fn compatible_contact(current: &GaitFrame, candidate: &GaitFrame) -> bool {
    if current.l_stance != candidate.l_stance || current.r_stance != candidate.r_stance {
        return false;
    }
    if current.walk_weight == 0.0 && candidate.walk_weight == 0.0 {
        return false;
    }
    if current.l_stance && current.r_stance && candidate.walk_weight < 0.08 {
        return true;
    }
    if (current.walk_weight - candidate.walk_weight).abs() > 0.38 {
        return false;
    }
    let phase_step = (candidate.phase_l - current.phase_l + 0.5).rem_euclid(1.0) - 0.5;
    current.walk_weight.min(candidate.walk_weight) <= 0.25 || (-0.005..=0.035).contains(&phase_step)
}

/// The projected sole at rest. A turn can pivot the unloaded end of the
/// foot about its contact point without dragging the loaded end sideways.
#[derive(Debug, Clone, Copy)]
struct Footprint {
    center: Vec3,
    yaw: f64,
}

impl Footprint {
    fn forward(&self) -> Vec3 {
        let (s, c) = self.yaw.sin_cos();
        Vec3::new(s, 0.0, c)
    }

    fn pivot(&mut self, desired: f64, radius: f64, dt: f64) {
        // Keep the footprint fixed during ordinary walking. Once the shin
        // twists by more than 28 degrees, turn about the heel or the ball.
        let error = wrap_angle_rad(desired - self.yaw);
        let excess = error.abs() - 28.0_f64.to_radians();
        if excess > 0.0 {
            let old = self.forward();
            let speed = (18.0 * excess).min(6.0);
            self.yaw = wrap_angle_rad(self.yaw + error.signum() * speed * dt);
            self.center = self.center.add(old.sub(self.forward()).scale(radius));
        }
    }
}

struct StepTarget {
    pivot_weight: f64,
    turn_request: f64,
    ankle: Vec3,
    hip: Vec3,
    phase: f64,
    stance: bool,
    weight: f64,
    yaw: f64,
    turn: f64,
    root: Vec3,
    outward: Vec3,
    other: Option<Footprint>,
    dt: f64,
}

#[derive(Debug, Clone, Copy)]
struct FootPose {
    ankle: Vec3,
    heel: Vec3,
    ball: Vec3,
    toe: Vec3,
    rocker: FootRockerPhase,
}

impl FootPose {
    fn solve(
        rig: &GaitRigParams,
        sole: Footprint,
        phase: f64,
        weight: f64,
        swing_lift: Option<f64>,
    ) -> Self {
        let (ankle, heel, ball, toe, rocker) = eval_3rocker_landmarks(
            rig,
            sole.center,
            sole.yaw,
            phase,
            weight,
            swing_lift.unwrap_or(0.0),
            swing_lift.is_none(),
        );
        Self {
            ankle,
            heel,
            ball,
            toe,
            rocker,
        }
    }

    fn aim_landing(
        &mut self,
        rig: &GaitRigParams,
        target: &StepTarget,
        direction: Vec3,
        limit_reach: bool,
    ) {
        let phase = target.phase;
        // On a quick turn the next heel has to land under the
        // arc of the hip. A straight stride plants the inside foot
        // too far ahead and across the other shin as the chest yaws.
        let tighten = min_jerk_window(target.turn.abs(), 1.1, 3.2);
        let foot_side = target.outward.x * target.yaw.cos() - target.outward.z * target.yaw.sin();
        let forward = Vec3::new(target.yaw.sin(), 0.0, target.yaw.cos());
        let inside = foot_side * target.turn.signum() > 0.0;
        let stride = if inside { 0.016 } else { 0.164 };
        let side = if inside { 0.142 } else { 0.125 };
        let landing = target
            .root
            .add(target.outward.scale(side))
            .add(forward.scale(stride));
        let shift = landing.sub(self.ankle);
        let settle = if target.stance {
            1.0
        } else {
            min_jerk_window(phase, 0.642, 0.914)
        };
        self.translate(Vec3::new(shift.x, 0.0, shift.z).scale(settle * tighten));

        // On a stationary turn, plan the ball of the supporting
        // foot on a circle around the pivot, one half stance ahead.
        let swivel = target.pivot_weight;
        if swivel > 0.0 {
            let advance = (target.turn_request * 0.37).clamp(-1.16, 1.16);
            let middle = target.outward.rotate_y(advance);
            let reach = target
                .root
                .add(middle.scale(0.132))
                .sub(direction.scale(rig.ball_fwd));
            let delta = reach.sub(self.ankle);
            self.translate(Vec3::new(delta.x, 0.0, delta.z).scale(settle * swivel));
        }

        // Land at most a quarter stride from the hip, blending the
        // reach bound in late in swing, before committing the plant.
        if limit_reach {
            let d = self.ankle.sub(target.hip);
            let planar = Vec3::new(d.x, 0.0, d.z);
            let radius = planar.len();
            let reach = 0.236 * rig.stride_length;
            if radius > reach {
                let blend = if target.stance {
                    1.0
                } else {
                    min_jerk_window(phase, 0.72, 0.96)
                };
                self.translate(planar.scale(blend * (reach / radius - 1.0)));
            }
        }
    }

    fn set_swing(&mut self, target: &StepTarget, previous: Option<Vec3>, gap: f64, max_step: f64) {
        let phase = target.phase;
        let clearance = self.heel.y.min(self.ball.y).min(self.toe.y);
        let lower = min_jerk_window(phase, 0.85, 1.0) * (clearance - 0.002).max(0.0);
        self.translate(Vec3::new(0.0, -lower, 0.0));
        let release = min_jerk_window(phase, 0.56, 0.68);
        if let Some(prev) = previous {
            // A stride cap applied to the Euclidean displacement can
            // erase the clearance correction. Spend the speed budget
            // in the separation direction first, then advance.
            let step = max_step * (0.10 + 0.90 * release);
            let side = target.outward;
            let d = self.ankle.sub(prev);
            let length = d.len();
            if length > step {
                let needed = gap - prev.sub(target.root).dot(side);
                let shift = (d.dot(side) * step / length).max(needed.min(step * 0.84));
                let tangent = d.sub(side.scale(d.dot(side)));
                let along = (step * step - shift * shift).max(0.0).sqrt();
                let move_to = side
                    .scale(shift)
                    .add(tangent.scale((along / tangent.len().max(1e-9)).min(1.0)));
                self.translate(move_to.sub(d));
            }
        }
        let min_y = self.heel.y.min(self.ball.y).min(self.toe.y);
        if min_y < 0.002 {
            self.translate(Vec3::new(0.0, 0.002 - min_y, 0.0));
        }
    }

    fn avoid_crossing(&mut self, rig: &GaitRigParams, target: &StepTarget) -> f64 {
        // Reserve a corridor for the other shoe, including its projected
        // toe and heel. Merely separating ankle centres fails in a pivot.
        let outward = target.outward;
        let mut edge = 0.055_f64;
        if let Some(other) = target.other {
            let spread = other.forward().dot(outward);
            let near = other.center.sub(target.root).dot(outward)
                + (spread * rig.toe_fwd).max(-spread * rig.heel_back);
            let own = self
                .toe
                .sub(self.ankle)
                .dot(outward)
                .min(self.heel.sub(self.ankle).dot(outward));
            edge = (near - own + 0.113).clamp(edge, 0.337);
        }
        let push = (edge - self.ankle.sub(target.root).dot(outward)).max(0.0);
        self.translate(outward.scale(push));
        edge
    }

    fn translate(&mut self, delta: Vec3) {
        self.ankle = self.ankle.add(delta);
        self.heel = self.heel.add(delta);
        self.ball = self.ball.add(delta);
        self.toe = self.toe.add(delta);
    }

    fn clamp_step(&mut self, previous: Option<Vec3>, step: f64) {
        if let Some(previous) = previous {
            let delta = self.ankle.sub(previous);
            let len = delta.len();
            if len > step {
                self.translate(delta.scale(step / len - 1.0));
            }
        }
    }
}

#[derive(Debug, Clone, Default)]
struct ContactLock {
    plant: Option<Footprint>,
    previous: Option<Footprint>,
    heading: f64,
    last_phase: f64,
    last_weight: f64,
    prev_ankle: Option<Vec3>,
}

impl ContactLock {
    fn place(&mut self, rig: &GaitRigParams, target: StepTarget) -> FootPose {
        let mut phase = target.phase;
        let mut weight = target.weight;
        let max_step = 3.0 * target.dt;
        if !target.stance {
            self.plant = None;
        }
        if let Some(plant) = &mut self.plant {
            // Roll an elevated heel flat around the existing contact on stop.
            if weight < 0.01 {
                phase = self.last_phase;
                weight = (self.last_weight - 7.5 * target.dt).max(0.0);
            }
            let pin = if phase < 0.124 && weight >= 0.04 {
                -rig.heel_back
            } else {
                rig.ball_fwd
            };
            plant.pivot(target.yaw, pin, target.dt);
            self.heading = plant.yaw;
        } else {
            // Carry yaw through clip changes. The ankle can move very little
            // while a heading discontinuity swings the toe across the stance leg.
            if self.prev_ankle.is_none() {
                self.heading = target.yaw;
            }
            let error = wrap_angle_rad(target.yaw + target.turn * 0.18 - self.heading);
            self.heading =
                wrap_angle_rad(self.heading + (14.4 * error).clamp(-6.0, 6.0) * target.dt);
            let mut sole = Footprint {
                center: target.ankle,
                yaw: self.heading,
            };
            let lift = (!target.stance).then_some(target.ankle.y - rig.ankle_height);
            let mut foot = FootPose::solve(rig, sole, phase, weight, lift);
            let offset = foot.ankle.sub(sole.center);
            if target.stance {
                foot.translate(offset.scale(-1.0));
            }

            foot.aim_landing(rig, &target, sole.forward(), self.prev_ankle.is_some());
            let gap = foot.avoid_crossing(rig, &target);
            if !target.stance {
                foot.set_swing(&target, self.prev_ankle, gap, max_step);
                self.last_phase = phase;
                self.last_weight = weight;
                return foot;
            }
            foot.clamp_step(self.prev_ankle, max_step);
            sole.center = foot.ankle.sub(offset);
            sole.center.y = 0.0;
            self.plant = Some(sole);
        }

        self.last_phase = phase;
        self.last_weight = weight;
        FootPose::solve(rig, self.plant.unwrap(), phase, weight, None)
    }

    fn toe_bend(&self, rocker: FootRockerPhase) -> f64 {
        match rocker {
            FootRockerPhase::AnkleRocker | FootRockerPhase::HeelRocker => 0.0,
            _ => clinical_mtp_toe_deg(self.last_phase) * self.last_weight,
        }
    }

    fn finish(
        &mut self,
        ankle: Vec3,
        heel: Vec3,
        ball: Vec3,
        rocker: FootRockerPhase,
        rig: &GaitRigParams,
    ) -> f64 {
        self.prev_ankle = Some(ankle);
        let Some(plant) = self.plant else {
            self.previous = None;
            return 0.0;
        };
        let (point, offset) = if rocker == FootRockerPhase::HeelRocker {
            (heel, -rig.heel_back)
        } else {
            (ball, rig.ball_fwd)
        };
        // Compare the actual world-space support with the same point of
        // the previous footprint, including a heel-to-ball handoff.
        let contact = Vec3::new(point.x, 0.0, point.z);
        let center = contact.sub(plant.forward().scale(offset));
        self.previous
            .replace(Footprint {
                center,
                yaw: plant.yaw,
            })
            .map_or(0.0, |prev| {
                let pin = prev.center.add(prev.forward().scale(offset));
                pin.sub(contact).len() * 1000.0
            })
    }
}

/// Vertical hip-to-ankle distance for the phase's target knee angle.
fn knee_height(rig: &GaitRigParams, phase: f64, horizontal_sq: f64) -> f64 {
    let knee = clinical_knee_flex_deg(phase).to_radians();
    let reach_sq = rig.thigh_len.powi(2)
        + rig.shin_len.powi(2)
        + 2.0 * rig.thigh_len * rig.shin_len * knee.cos();
    (reach_sq - horizontal_sq).max(0.0).sqrt()
}

/// Move the torso as a unit, preserving all upper-body segment lengths.
fn fit_support_height(out: &mut GaitFrame, rig: &GaitRigParams, prev_height: Option<f64>, dt: f64) {
    let reach = leg_reach(rig.thigh_len, rig.shin_len);
    let mut ceiling = f64::INFINITY;
    let base_y = out.pelvis_pos.y;
    let mut want_y = base_y;
    for (stance, hip, ankle, phase) in [
        (out.l_stance, out.l_hip_pos, out.l_ankle_pos, out.phase_l),
        (out.r_stance, out.r_hip_pos, out.r_ankle_pos, out.phase_r),
    ] {
        let d = hip.sub(ankle);
        let h2 = d.x * d.x + d.z * d.z;
        let allowed = (reach * reach - h2).max(0.0).sqrt();
        if stance {
            ceiling = ceiling.min(base_y + allowed - d.y);
            // Follow the load-bearing leg through knee flexion and extension.
            let blend = min_jerk_window(phase, 0.00, 0.10)
                * (1.0 - min_jerk_window(phase, 0.36, 0.49))
                * out.walk_weight;
            let y = knee_height(rig, phase, h2);
            want_y += (y - d.y) * blend;
        } else if phase > 0.80 {
            // Start transferring weight toward the *landing* ankle height.
            // Following the lifted foot until contact causes a late hip drop.
            let (landing, ..) =
                eval_3rocker_landmarks(rig, Vec3::ZERO, 0.0, 0.0, out.walk_weight, 0.0, true);
            let remaining = (ankle.y - landing.y).max(0.0);
            let anticipation = min_jerk_window(phase, 0.80, 0.99) * out.walk_weight;
            want_y = want_y.min(base_y + anticipation * (allowed - remaining - d.y));
        }
    }
    if let Some(prev) = prev_height {
        // Filter both directions. The hard reach ceiling still wins.
        want_y = prev + clamp((want_y - prev) * 0.6, -dt * 0.42, dt * 0.42);
    }
    let drop = base_y - want_y.min(ceiling);
    if drop != 0.0 {
        for point in [
            &mut out.pelvis_pos,
            &mut out.l_hip_pos,
            &mut out.r_hip_pos,
            &mut out.spine_mid_pos,
            &mut out.thorax_pos,
            &mut out.neck_pos,
            &mut out.head_pos,
            &mut out.l_shoulder_pos,
            &mut out.l_elbow_pos,
            &mut out.l_wrist_pos,
            &mut out.r_shoulder_pos,
            &mut out.r_elbow_pos,
            &mut out.r_wrist_pos,
        ] {
            point.y -= drop;
        }
    }
}

/// Follow the opposite hip after contact IK, keeping the elbow and wrist
/// springs alive across clip changes. Constants are for the 60 Hz controller.
#[derive(Debug, Clone, Copy)]
struct ArmFollowThrough {
    shoulder: SecondOrderPendulum,
    elbow: SecondOrderPendulum,
    wrist: SecondOrderPendulum,
}

impl Default for ArmFollowThrough {
    fn default() -> Self {
        Self {
            shoulder: SecondOrderPendulum::new(0.0),
            elbow: SecondOrderPendulum::new(16.0),
            wrist: SecondOrderPendulum::new(2.0),
        }
    }
}

impl ArmFollowThrough {
    fn step(&mut self, arm: &mut [f64], hip_error: f64, weight: f64, dt: f64) {
        let target = 0.35 * clamp(hip_error, -20.0, 20.0) * weight;
        arm[0] += self.shoulder.step(target, 0.0, 28.0, 0.8, dt);
        let carry = lerp(13.5, 32.5, clamp((arm[0] + 14.0) / 28.0, 0.0, 1.0));
        arm[1] = self
            .elbow
            .step(lerp(16.0, carry, weight), 0.0, 23.0, 0.84, dt);
        arm[2] = self
            .wrist
            .step(0.42 * arm[0] + 0.58 * (arm[1] - 23.0), 0.0, 26.0, 0.84, dt);
    }
}

/// Eight-way motion matching with critically damped pose offsets and world-space contact locks.
#[derive(Debug, Clone)]
pub struct MotionMatchingController {
    pub root_pos: Vec3,
    pub root_yaw: f64,
    pub cur_clip: usize,
    pub cur_frame: usize,
    /// Last indexed pose, including while playing an unindexed tail.
    pub cur_global_idx: usize,
    pub inertialize_tau_s: f64,
    pub search_interval_frames: usize,
    pub frame_counter: usize,
    pub clip_switch_count: usize,
    pub max_joint_delta_deg: f64,

    // C1 Inertialization spring offsets across all 40 scalar pose DOFs + C2 root velocity smoothing!
    offsets: [CriticallyDampedOffset; POSE_DOF_COUNT],
    prev_out_dofs: [f64; POSE_DOF_COUNT],
    prev_out_vel: [f64; POSE_DOF_COUNT],
    root_vx_tracker: CriticallyDampedTracker,
    root_vz_tracker: CriticallyDampedTracker,
    root_vyaw_tracker: CriticallyDampedTracker,
    initialized: bool,

    arms: [ArmFollowThrough; 2],
    left_lock: ContactLock,
    right_lock: ContactLock,
}

impl MotionMatchingController {
    pub fn new(init_pos: Vec3, init_yaw: f64, inertialize_tau_s: f64) -> Self {
        Self {
            root_pos: init_pos,
            root_yaw: init_yaw,
            cur_clip: 0,
            cur_frame: 0,
            cur_global_idx: 0,
            inertialize_tau_s: clamp(inertialize_tau_s, 0.08, 0.16),
            search_interval_frames: 8, // Search every 133 ms (8 ticks @ 60 Hz) for crisp, non-jittery clip cadence!
            frame_counter: 0,
            clip_switch_count: 0,
            max_joint_delta_deg: 0.0,
            offsets: [CriticallyDampedOffset::default(); POSE_DOF_COUNT],
            prev_out_dofs: [0.0; POSE_DOF_COUNT],
            prev_out_vel: [0.0; POSE_DOF_COUNT],
            root_vx_tracker: CriticallyDampedTracker::new(0.0),
            root_vz_tracker: CriticallyDampedTracker::new(0.0),
            root_vyaw_tracker: CriticallyDampedTracker::new(0.0),
            initialized: false,
            arms: [ArmFollowThrough::default(); 2],
            left_lock: ContactLock::default(),
            right_lock: ContactLock::default(),
        }
    }

    // Steer the pelvis around a stance foot before the hip crosses the
    // shoe. The predicted toe and heel give opposite bounds on lateral
    // velocity. Relax each bound before that foot lifts from the ground.
    fn steer_around_support(
        &self,
        rig: &GaitRigParams,
        src: &GaitFrame,
        lateral: f64,
        forward: f64,
        turn: f64,
    ) -> (f64, f64) {
        if turn.abs() < 0.25 && lateral.abs() < 0.01 {
            return (lateral, forward);
        }
        let horizon = 0.166;
        let (s, c) = (self.root_yaw + turn * horizon).sin_cos();
        let left = Vec3::new(c, 0., -s);
        let fwd = Vec3::new(s, 0., c);
        let future = self.root_pos.add(arc_displacement(
            self.root_yaw,
            lateral,
            forward,
            turn,
            horizon,
        ));
        let mut bounds = [-1.15_f64; 2];
        let mut back = 0.0_f64;
        for (idx, lock, stance, phase, side) in [
            (0, &self.left_lock, src.l_stance, src.phase_l, 1.0),
            (1, &self.right_lock, src.r_stance, src.phase_r, -1.0),
        ] {
            if let (Some(plant), true) = (lock.plant, stance) {
                let outward = left.scale(side);
                let edge = plant.forward().dot(outward);
                let margin = plant.center.sub(future).dot(outward)
                    + (edge * rig.toe_fwd).min(-edge * rig.heel_back);
                let release = 1.0 - min_jerk_window(phase, 0.4, 0.6);
                bounds[idx] = ((0.035 - margin) / horizon).clamp(-1.15, 1.15) * release;
                let pivot = plant.center.add(plant.forward().scale(rig.ball_fwd));
                let stride = pivot.sub(future).dot(fwd) - rig.ball_fwd;
                back = back.min(((0.227 + stride) / horizon).max(-1.28));
            }
        }
        let [l, r] = bounds;
        let mix = min_jerk_window(turn.abs(), 0.28, 1.54);
        let adjust = if l + r > 0.0 {
            0.5 * (r - l)
        } else {
            0.0_f64.clamp(r, -l)
        };
        (
            lateral + adjust * mix.max(min_jerk_window(lateral.abs(), 0.015, 0.16)),
            forward + back * mix * 0.79,
        )
    }

    /// Predict where the hip will be at weight transfer. If that point
    /// is out of reach, shorten the travel before smoothing root velocity.
    /// Never break the sole lock or move a footprint to accommodate a turn.
    fn support_speed_limit(
        &self,
        rig: &GaitRigParams,
        src: &GaitFrame,
        lateral: f64,
        forward: f64,
        turn: f64,
    ) -> f64 {
        let mut limit = 1.0_f64;
        let reach = 0.366 * (rig.thigh_len + rig.shin_len);
        for (lock, stance, phase, side) in [
            (&self.left_lock, src.l_stance, src.phase_l, 1.0),
            (&self.right_lock, src.r_stance, src.phase_r, -1.0),
        ] {
            let (Some(plant), true) = (lock.plant, stance) else {
                continue;
            };
            // Midpoint of double support plus one velocity response time.
            let t = ((0.54 - phase) * 2.0 / rig.cadence_steps_per_s).max(0.0) + 0.05;
            let (s, c) = (self.root_yaw + turn * t).sin_cos();
            let hip = Vec3::new(c, 0.0, -s).scale(side * rig.hip_half_width);
            let d = self.root_pos.add(hip).sub(plant.center);
            let v = arc_displacement(self.root_yaw, lateral, forward, turn, t);
            // Restrict the lateral reach too. A stride that fits inside
            // the radial limit can still pull the opposite hip over a shoe.
            let outward = Vec3::new(c, 0.0, -s).scale(side);
            let side_step = v.dot(outward);
            if side_step > 1e-6 && turn.abs() > 0.35 {
                limit = limit.min(((0.185 - d.dot(outward)) / side_step).max(0.0));
            }
            // Positive exit root of |d + scale * v|^2 = reach^2.
            let vv = v.dot(v);
            if vv > 1e-8 && d.add(v).len() > reach {
                let dot = d.dot(v);
                let disc = dot * dot + vv * (reach * reach - d.dot(d));
                limit = limit.min(((disc.max(0.0).sqrt() - dot) / vv).max(0.0));
            }
        }
        limit
    }

    /// Advance one 60 Hz tick: run Holden feature search (on interval), apply C1 inertialization
    /// on clip transitions, lock stance feet in world space, and emit full `GaitFrame`.
    pub fn step(
        &mut self,
        db: &MotionDatabase,
        query: &MotionQuery,
        out_frame_idx: usize,
    ) -> GaitFrame {
        let dt = 1.0 / db.fps;
        let cur_clip_ref = &db.clips[self.cur_clip];
        let src_cur = &cur_clip_ref.frames[self.cur_frame];
        let indexed = db.feature_index(self.cur_clip, self.cur_frame);
        let current = indexed.map_or_else(
            || db.normalize_query(&extract_clip_feature(cur_clip_ref, self.cur_frame)),
            |idx| db.norm_features[idx],
        );
        // Foot velocities and vertical hip velocity are already in local
        // feature space. Update only the requested trajectory and realized
        // ankles, retaining cyclic hip motion relative to the clip root.
        let mut norm_q = current;
        let normalize =
            |d: usize, x: f64| (x - db.feat_mean[d]) * db.feat_inv_std[d] * db.feat_weights[d];
        for (d, &sample) in query.future_traj.iter().flatten().enumerate() {
            norm_q[d] = normalize(d, sample);
        }
        if self.initialized {
            for (d, &p) in self.prev_out_dofs[34..40].iter().enumerate() {
                norm_q[d + 12] = normalize(d + 12, p);
            }
        }
        let (dx, dz, _) = cur_clip_ref.root_deltas[self.cur_frame];
        norm_q[24] +=
            (query.desired_lat_mps - dx * db.fps) * db.feat_inv_std[24] * db.feat_weights[24];
        norm_q[26] +=
            (query.desired_speed_mps - dz * db.fps) * db.feat_inv_std[26] * db.feat_weights[26];
        let t0 = Instant::now();
        // A stop can arrive between periodic searches. Accept a resting
        // loop as soon as both feet can take the load.
        let speed = query.desired_speed_mps.hypot(query.desired_lat_mps);
        let turning = query.desired_yaw_rate_rad_s.abs();
        let moving = speed >= 0.05 || turning >= 0.1;
        let at_rest = cur_clip_ref.looping && src_cur.walk_weight == 0.0;
        let settle =
            self.initialized && !at_rest && src_cur.l_stance && src_cur.r_stance && !moving;
        let search = !self.initialized
            || settle
            || self
                .frame_counter
                .is_multiple_of(self.search_interval_frames.max(1));
        let found = if search {
            db.search_filtered(
                &norm_q,
                indexed.filter(|_| self.initialized && !settle && !(moving && at_rest)),
                |ci| {
                    let clip = &db.clips[ci];
                    if !moving && (!self.initialized || settle) {
                        return clip.looping && clip.frames[0].walk_weight == 0.0;
                    }
                    // Repeatedly seeking the same pivot can prevent toe-off.
                    (!self.initialized || ci != self.cur_clip || indexed.is_none())
                        && clip.supports_motion(
                            query,
                            moving,
                            self.initialized && src_cur.walk_weight < 0.05,
                        )
                },
                |idx| {
                    let (ci, fi) = db.frame_index[idx];
                    !self.initialized
                        || settle
                        || compatible_contact(src_cur, &db.clips[ci].frames[fi])
                },
            )
        } else {
            None
        };
        let mut next_clip = self.cur_clip;
        let mut next_frame = self.cur_frame;
        let mut transition = false;
        let best_cost = if let Some((idx, cost)) = found {
            let (ci, fi) = db.frame_index[idx];
            if !self.initialized || ci != self.cur_clip || fi.abs_diff(self.cur_frame) > 4 {
                next_clip = ci;
                next_frame = fi;
                transition = self.initialized;
            }
            cost
        } else {
            // Continue through a playback-only tail, even when there is no
            // compatible candidate at the scheduled search tick.
            squared_dist(&norm_q, &current)
        };
        let search_us = t0.elapsed().as_secs_f64() * 1e6;
        if self.initialized && !transition {
            if self.cur_frame + 1 < cur_clip_ref.frames.len() {
                next_frame += 1;
            } else if cur_clip_ref.looping {
                next_frame = cur_clip_ref.loop_start();
                transition = true;
            }
        }

        if transition {
            let new_src = &db.clips[next_clip].frames[next_frame];
            let new_dofs = pack_pose_dofs(new_src);
            let new_next_f = (next_frame + 1).min(db.clips[next_clip].frames.len() - 1);
            let new_next_dofs = pack_pose_dofs(&db.clips[next_clip].frames[new_next_f]);
            for d in 0..POSE_DOF_COUNT {
                let target_v = (new_next_dofs[d] - new_dofs[d]) * db.fps;
                // Linear position channels (pelvis [0..3], ankles [34..40]) are in meters/s; angles [3..34] in deg/s!
                let is_linear = !(3..34).contains(&d);
                let v_lim = if d < 3 {
                    0.35
                } else if d >= 34 {
                    1.5
                } else {
                    28.0
                };
                let mut pos_off = if is_linear {
                    self.prev_out_dofs[d] - new_dofs[d]
                } else {
                    wrap_angle_deg(self.prev_out_dofs[d] - new_dofs[d])
                };
                // The live shoulder spring is added after inertialization.
                // Carry only the underlying clip motion into the new offset.
                let mut velocity = self.prev_out_vel[d];
                if matches!(d, 26 | 29) {
                    let spring = &self.arms[(d - 26) / 3].shoulder;
                    pos_off -= spring.x;
                    velocity -= spring.v;
                }
                self.offsets[d].reset(pos_off, clamp(velocity - target_v, -v_lim, v_lim));
            }
            if self.cur_clip != next_clip {
                self.clip_switch_count += 1;
            }
        }
        self.cur_clip = next_clip;
        self.cur_frame = next_frame;
        if let Some(index) = db.feature_index(next_clip, next_frame) {
            self.cur_global_idx = index;
        }

        let active_clip = &db.clips[self.cur_clip];
        let (dlx, dlz, _) = active_clip.root_deltas[self.cur_frame];
        let stride_speed = dlx.hypot(dlz) * db.fps;
        let factor = if moving {
            (stride_speed / speed.max(0.01)).min(1.0)
        } else {
            0.0
        };
        let raw_vx = query.desired_lat_mps * factor;
        let raw_vz = query.desired_speed_mps * factor;
        // Use the clip for stride speed and the request for direction.
        // A pure strafe or turn must not carry the actor forward.
        // A turn on the spot must have room for a replacement step.
        // The standing root cannot orbit the planted shoe as in a moving
        // pivot. Limit its angle per step, fading to full rate in travel.
        let in_place = 1.0 - min_jerk_window(speed, 0.05, 0.42);
        let angular_limit = lerp(5.4, db.rig.cadence_steps_per_s * 0.91, in_place);
        let raw_vyaw = if moving {
            clamp(query.desired_yaw_rate_rad_s, -angular_limit, angular_limit)
        } else {
            0.0
        };
        let src = &active_clip.frames[self.cur_frame];
        let limit = self.support_speed_limit(&db.rig, src, raw_vx, raw_vz, raw_vyaw);
        let (corrected, along) = self.steer_around_support(
            &db.rig,
            src,
            raw_vx * limit,
            raw_vz * limit,
            if speed > 0.001 { raw_vyaw } else { 0.0 },
        );
        let smooth_vyaw = self.root_vyaw_tracker.step(raw_vyaw, dt, 0.052);
        let steering = min_jerk_window(smooth_vyaw.abs(), 0.15, 1.65).max(min_jerk_window(
            raw_vx.abs(),
            0.05,
            0.32,
        ));
        let response = lerp(0.052, 0.097, steering);
        let smooth_vx = self.root_vx_tracker.step(corrected, dt, response);
        let smooth_vz = self.root_vz_tracker.step(along, dt, response);
        self.root_yaw = wrap_angle_rad(self.root_yaw + smooth_vyaw * dt);
        let fwd = Vec3::new(self.root_yaw.sin(), 0.0, self.root_yaw.cos());
        let left = Vec3::new(self.root_yaw.cos(), 0.0, -self.root_yaw.sin());
        let previous_root = self.root_pos;
        self.root_pos = self
            .root_pos
            .add(left.scale(smooth_vx * dt))
            .add(fwd.scale(smooth_vz * dt));

        // Reconstruct the pose after advancing the root.
        let src_dofs = pack_pose_dofs(src);
        let mut out_dofs = [0.0; POSE_DOF_COUNT];
        // Let the upper body follow through a tight pivot. Without the
        // longer blend its arm swing and the turn peak on the same tick.
        let turn_blend = min_jerk_window(smooth_vyaw.abs(), 0.5, 3.0);
        let body = OffsetStep::new(dt, self.inertialize_tau_s);
        let upper = OffsetStep::new(dt, self.inertialize_tau_s * (1.0 + turn_blend));
        for d in 0..POSE_DOF_COUNT {
            let response = if (6..=17).contains(&d) || (26..=33).contains(&d) {
                upper
            } else {
                body
            };
            response.apply(&mut self.offsets[d]);
            out_dofs[d] = src_dofs[d] + self.offsets[d].x;
        }

        // A correction to the planted leg also changes the opposite
        // shoulder drive. Feed the realized hip through one tick later.
        for (i, idx, opp) in [(0, 26, 19), (1, 29, 18)] {
            let err = if self.initialized {
                self.prev_out_dofs[opp] - out_dofs[opp]
            } else {
                0.0
            };
            self.arms[i].step(&mut out_dofs[idx..idx + 3], err, src.walk_weight, dt);
        }
        let mut out = reconstruct_world_frame(
            &db.rig,
            src,
            &out_dofs,
            self,
            out_frame_idx,
            (out_frame_idx.saturating_sub(1) as f64) * dt,
        );

        let l1 = db.rig.thigh_len;
        let l2 = db.rig.shin_len;

        let target = |hip, ankle, phase, stance, outward, other| StepTarget {
            hip,
            ankle,
            phase,
            stance,
            outward,
            other,
            dt,
            pivot_weight: in_place * min_jerk_window(raw_vyaw.abs(), 0.14, 1.14),
            turn_request: raw_vyaw,
            weight: out.walk_weight,
            yaw: self.root_yaw,
            turn: smooth_vyaw,
            root: self.root_pos,
        };
        let left_target = target(
            out.l_hip_pos,
            out.l_ankle_pos,
            out.phase_l,
            out.l_stance,
            left,
            self.right_lock.previous,
        );
        let right_target = target(
            out.r_hip_pos,
            out.r_ankle_pos,
            out.phase_r,
            out.r_stance,
            left.scale(-1.0),
            self.left_lock.previous,
        );
        let left = self.left_lock.place(&db.rig, left_target);
        let right = self.right_lock.place(&db.rig, right_target);
        out.l_mtp_toe_deg = self.left_lock.toe_bend(left.rocker);
        out.r_mtp_toe_deg = self.right_lock.toe_bend(right.rocker);
        (
            out.l_ankle_pos,
            out.l_heel_pos,
            out.l_ball_pos,
            out.l_toe_pos,
            out.l_rocker,
        ) = (left.ankle, left.heel, left.ball, left.toe, left.rocker);
        (
            out.r_ankle_pos,
            out.r_heel_pos,
            out.r_ball_pos,
            out.r_toe_pos,
            out.r_rocker,
        ) = (right.ankle, right.heel, right.ball, right.toe, right.rocker);
        fit_support_height(
            &mut out,
            &db.rig,
            self.initialized.then_some(self.prev_out_dofs[1]),
            dt,
        );

        for (ankle, heel, ball, toe, hip, phase, stance) in [
            (
                &mut out.l_ankle_pos,
                &mut out.l_heel_pos,
                &mut out.l_ball_pos,
                &mut out.l_toe_pos,
                out.l_hip_pos,
                out.phase_l,
                out.l_stance,
            ),
            (
                &mut out.r_ankle_pos,
                &mut out.r_heel_pos,
                &mut out.r_ball_pos,
                &mut out.r_toe_pos,
                out.r_hip_pos,
                out.phase_r,
                out.r_stance,
            ),
        ] {
            if !stance {
                // Refit the swing height after weight transfer. A low hip
                // should not double the knee bend or sink the toe.
                let d = hip.sub(*ankle);
                let min_drop = knee_height(&db.rig, phase, d.x * d.x + d.z * d.z);
                let blend =
                    min_jerk_window(phase, 0.57, 0.70) * (1.0 - min_jerk_window(phase, 0.82, 0.98));
                let clearance = (heel.y.min(ball.y).min(toe.y) - 0.012).max(0.0);
                let lower = clamp(min_drop - d.y, 0.0, clearance) * blend;
                for p in [ankle, heel, ball, toe] {
                    p.y -= lower;
                }
            }
        }

        let knee_pole = Vec3::new(self.root_yaw.sin(), 0.08, self.root_yaw.cos());
        let l_ank_raw = out.l_ankle_pos;
        let (lk, la_ex, l_kf) = solve_rigid_leg_ik(out.l_hip_pos, l_ank_raw, l1, l2, knee_pole);
        let (lh, lb, lt) = rigidly_align_foot_to_ankle(
            l_ank_raw,
            la_ex,
            out.l_heel_pos,
            out.l_ball_pos,
            out.l_toe_pos,
        );
        out.l_knee_pos = lk;
        out.l_ankle_pos = la_ex;
        out.l_heel_pos = lh;
        out.l_ball_pos = lb;
        out.l_toe_pos = lt;
        out.l_knee_flex_deg = l_kf;
        let l_th = lk.sub(out.l_hip_pos);
        out.l_hip_flex_deg = l_th.dot(fwd).atan2((-l_th.y).max(1e-4)).to_degrees();

        let r_ank_raw = out.r_ankle_pos;
        let (rk, ra_ex, r_kf) = solve_rigid_leg_ik(out.r_hip_pos, r_ank_raw, l1, l2, knee_pole);
        let (rh, rb, rt) = rigidly_align_foot_to_ankle(
            r_ank_raw,
            ra_ex,
            out.r_heel_pos,
            out.r_ball_pos,
            out.r_toe_pos,
        );
        out.r_knee_pos = rk;
        out.r_ankle_pos = ra_ex;
        out.r_heel_pos = rh;
        out.r_ball_pos = rb;
        out.r_toe_pos = rt;
        out.r_knee_flex_deg = r_kf;
        let r_th = rk.sub(out.r_hip_pos);
        out.r_hip_flex_deg = r_th.dot(fwd).atan2((-r_th.y).max(1e-4)).to_degrees();

        out.l_skate_mm = self.left_lock.finish(
            out.l_ankle_pos,
            out.l_heel_pos,
            out.l_ball_pos,
            out.l_rocker,
            &db.rig,
        );
        out.r_skate_mm = self.right_lock.finish(
            out.r_ankle_pos,
            out.r_heel_pos,
            out.r_ball_pos,
            out.r_rocker,
            &db.rig,
        );

        // Both the measured step and the next transition must see the
        // constrained output, including the knees and the planted ankles.
        let final_dofs = pack_pose_dofs(&out);
        if self.initialized {
            for (d, &val) in final_dofs.iter().enumerate() {
                let mut delta = val - self.prev_out_dofs[d];
                if (3..34).contains(&d) {
                    delta = wrap_angle_deg(delta);
                    self.max_joint_delta_deg = self.max_joint_delta_deg.max(delta.abs());
                }
                self.prev_out_vel[d] = delta * db.fps;
            }
        }
        self.prev_out_dofs = final_dofs;
        self.initialized = true;
        self.frame_counter += 1;

        out.root_speed_mps = self.root_pos.sub(previous_root).len() / dt;
        out.matched_clip = Some(active_clip.name);
        out.matched_clip_frame = Some(self.cur_frame);
        out.mm_feature_cost = Some(best_cost);
        out.mm_search_us = Some(search_us);
        out
    }
}

fn pack_pose_dofs(f: &GaitFrame) -> [f64; POSE_DOF_COUNT] {
    let yaw = f.root_yaw_deg.to_radians();
    let pelv_loc = world_to_local_xz(f.root_pos, yaw, f.pelvis_pos);
    let l_ank_loc = world_to_local_xz(f.root_pos, yaw, f.l_ankle_pos);
    let r_ank_loc = world_to_local_xz(f.root_pos, yaw, f.r_ankle_pos);
    [
        pelv_loc.x,
        pelv_loc.y,
        pelv_loc.z,
        f.pelvis_rot_deg[0],
        f.pelvis_rot_deg[1],
        f.pelvis_rot_deg[2],
        f.lumbar_rot_deg[1],
        f.lumbar_rot_deg[2],
        f.thorax_rot_deg[0],
        f.thorax_rot_deg[1],
        f.thorax_rot_deg[2],
        f.neck_rot_deg[0],
        f.neck_rot_deg[1],
        f.neck_rot_deg[2],
        f.head_rot_deg[0],
        f.head_rot_deg[1],
        f.head_rot_deg[2],
        f.head_world_roll_deg,
        f.l_hip_flex_deg,
        f.r_hip_flex_deg,
        f.l_knee_flex_deg,
        f.r_knee_flex_deg,
        f.l_ankle_pitch_deg,
        f.r_ankle_pitch_deg,
        f.l_mtp_toe_deg,
        f.r_mtp_toe_deg,
        f.l_shoulder_pitch_deg,
        f.l_elbow_flex_deg,
        f.l_wrist_flex_deg,
        f.r_shoulder_pitch_deg,
        f.r_elbow_flex_deg,
        f.r_wrist_flex_deg,
        f.centripetal_roll_deg,
        f.eye_world_yaw_deg,
        l_ank_loc.x,
        l_ank_loc.y,
        l_ank_loc.z,
        r_ank_loc.x,
        r_ank_loc.y,
        r_ank_loc.z,
    ]
}

fn reconstruct_world_frame(
    rig: &GaitRigParams,
    src: &GaitFrame,
    dofs: &[f64; POSE_DOF_COUNT],
    root: &MotionMatchingController,
    frame_idx: usize,
    time_s: f64,
) -> GaitFrame {
    let root_pos = root.root_pos;
    let root_yaw = root.root_yaw;
    let tuck = min_jerk_window(root.root_vyaw_tracker.x.abs(), 1.15, 4.45);
    let fwd = Vec3::new(root_yaw.sin(), 0.0, root_yaw.cos());
    let left = Vec3::new(root_yaw.cos(), 0.0, -root_yaw.sin());

    let pelvis_pos = Vec3::new(
        root_pos.x + left.x * dofs[0] + fwd.x * dofs[2],
        dofs[1].max(0.35),
        root_pos.z + left.z * dofs[0] + fwd.z * dofs[2],
    );

    // Rigid hip sockets attached directly to inertialized pelvis pose!
    let pelv_roll_r = dofs[5].to_radians();
    let pelv_yaw_r = root_yaw + dofs[4].to_radians();
    let pelv_left = Vec3::new(pelv_yaw_r.cos(), 0.0, -pelv_yaw_r.sin());
    let l_hip_pos = pelvis_pos
        .add(pelv_left.scale(rig.hip_half_width * pelv_roll_r.cos()))
        .add(Vec3::new(0.0, rig.hip_half_width * pelv_roll_r.sin(), 0.0));
    let r_hip_pos = pelvis_pos
        .add(pelv_left.scale(-rig.hip_half_width * pelv_roll_r.cos()))
        .add(Vec3::new(0.0, -rig.hip_half_width * pelv_roll_r.sin(), 0.0));

    // C1-inertialized world-space ankle positions (eliminating clip-switch positional teleports!)
    let l_ank_in = Vec3::new(
        root_pos.x + left.x * dofs[34] + fwd.x * dofs[36],
        dofs[35].max(rig.ankle_height),
        root_pos.z + left.z * dofs[34] + fwd.z * dofs[36],
    );
    let r_ank_in = Vec3::new(
        root_pos.x + left.x * dofs[37] + fwd.x * dofs[39],
        dofs[38].max(rig.ankle_height),
        root_pos.z + left.z * dofs[37] + fwd.z * dofs[39],
    );

    // Rebuild the upper-body chain from the blended pose to preserve bone length.
    let pelv_up = Vec3::new(
        -pelv_left.x * pelv_roll_r.sin(),
        pelv_roll_r.cos(),
        -pelv_left.z * pelv_roll_r.sin(),
    );
    let spine_mid_pos = pelvis_pos.add(pelv_up.scale(rig.spine_to_thorax * 0.52));

    let torso_world_roll_r = (dofs[5] + dofs[7] + dofs[10]).to_radians();
    let thorax_pitch_r = dofs[8].to_radians();
    let thorax_yaw_r = root_yaw + dofs[9].to_radians();
    let thorax_left = Vec3::new(thorax_yaw_r.cos(), 0.0, -thorax_yaw_r.sin());
    let thorax_fwd = Vec3::new(thorax_yaw_r.sin(), 0.0, thorax_yaw_r.cos());
    let thorax_up = Vec3::new(
        -thorax_left.x * torso_world_roll_r.sin() + thorax_fwd.x * thorax_pitch_r.sin(),
        torso_world_roll_r.cos(),
        -thorax_left.z * torso_world_roll_r.sin() + thorax_fwd.z * thorax_pitch_r.sin(),
    )
    .normalized_or(Vec3::new(0.0, 1.0, 0.0));

    let thorax_pos = spine_mid_pos.add(thorax_up.scale(rig.spine_to_thorax * 0.48));
    let neck_pos = thorax_pos.add(thorax_up.scale(rig.thorax_to_neck));
    let head_pos = neck_pos.add(Vec3::new(0.0, rig.neck_to_head, 0.0));

    let l_shoulder_pos = thorax_pos
        .add(thorax_left.scale(rig.shoulder_half_width))
        .add(thorax_up.scale(rig.shoulder_y_rel_thorax));
    let r_shoulder_pos = thorax_pos
        .add(thorax_left.scale(-rig.shoulder_half_width))
        .add(thorax_up.scale(rig.shoulder_y_rel_thorax));

    let arm_fk = |sh_pos: Vec3,
                  side: f64,
                  sh_pitch_deg: f64,
                  sh_abd_deg: f64,
                  el_flex_deg: f64|
     -> (Vec3, Vec3) {
        let sp = sh_pitch_deg.to_radians();
        let sa = sh_abd_deg.to_radians();
        let ua_dir = thorax_up
            .scale(-sp.cos() * sa.cos())
            .add(thorax_fwd.scale(sp.sin()))
            .add(thorax_left.scale(side * sa.sin()))
            .normalized_or(Vec3::new(0.0, -1.0, 0.0));
        let elbow = sh_pos.add(ua_dir.scale(rig.upper_arm_len));

        let fa_pitch = (sh_pitch_deg + el_flex_deg).to_radians();
        let fa_inward = (sh_abd_deg * 0.45 - 8.75 * tuck).to_radians();
        let fa_dir = thorax_up
            .scale(-fa_pitch.cos() * fa_inward.cos())
            .add(thorax_fwd.scale(fa_pitch.sin()))
            .add(thorax_left.scale(side * fa_inward.sin()))
            .normalized_or(Vec3::new(0.0, -1.0, 0.0));
        let wrist = elbow.add(fa_dir.scale(rig.forearm_len));
        (elbow, wrist)
    };
    let l_sh_abd = 6.2 - 2.1 * tuck + 1.2 * (dofs[26] / 20.0).abs();
    let r_sh_abd = 6.2 - 2.1 * tuck + 1.2 * (dofs[29] / 20.0).abs();
    let (l_elbow_pos, l_wrist_pos) = arm_fk(l_shoulder_pos, 1.0, dofs[26], l_sh_abd, dofs[27]);
    let (r_elbow_pos, r_wrist_pos) = arm_fk(r_shoulder_pos, -1.0, dofs[29], r_sh_abd, dofs[30]);

    let mut out = src.clone();
    out.frame = frame_idx;
    out.time_s = time_s;
    out.root_pos = root_pos;
    out.root_yaw_deg = root_yaw.to_degrees();
    out.pelvis_pos = pelvis_pos;
    out.spine_mid_pos = spine_mid_pos;
    out.thorax_pos = thorax_pos;
    out.neck_pos = neck_pos;
    out.head_pos = head_pos;
    out.l_hip_pos = l_hip_pos;
    out.l_ankle_pos = l_ank_in;
    out.r_hip_pos = r_hip_pos;
    out.r_ankle_pos = r_ank_in;
    out.l_shoulder_pos = l_shoulder_pos;
    out.l_elbow_pos = l_elbow_pos;
    out.l_wrist_pos = l_wrist_pos;
    out.r_shoulder_pos = r_shoulder_pos;
    out.r_elbow_pos = r_elbow_pos;
    out.r_wrist_pos = r_wrist_pos;
    out.l_shoulder_abduct_deg = l_sh_abd;
    out.r_shoulder_abduct_deg = r_sh_abd;

    out.pelvis_rot_deg = [dofs[3], dofs[4], dofs[5]];
    out.lumbar_rot_deg = [0.0, dofs[6], dofs[7]];
    out.thorax_rot_deg = [dofs[8], dofs[9], dofs[10]];
    out.neck_rot_deg = [dofs[11], dofs[12], dofs[13]];
    out.head_rot_deg = [dofs[14], dofs[15], dofs[16]];
    out.head_world_roll_deg = clamp(dofs[17], -1.15, 1.15);
    out.l_hip_flex_deg = dofs[18];
    out.r_hip_flex_deg = dofs[19];
    out.l_knee_flex_deg = dofs[20];
    out.r_knee_flex_deg = dofs[21];
    out.l_ankle_pitch_deg = dofs[22];
    out.r_ankle_pitch_deg = dofs[23];
    out.l_shoulder_pitch_deg = dofs[26];
    out.l_elbow_flex_deg = dofs[27];
    out.l_wrist_flex_deg = dofs[28];
    out.r_shoulder_pitch_deg = dofs[29];
    out.r_elbow_flex_deg = dofs[30];
    out.r_wrist_flex_deg = dofs[31];
    out.centripetal_roll_deg = dofs[32];
    out.eye_world_yaw_deg = dofs[33];

    out
}

/// Performance benchmark telemetry for single-agent & N-resident Motion Matching batches.
#[derive(Debug, Clone)]
pub struct MotionMatchingBenchmark {
    pub num_clips: usize,
    pub database_frames: usize,
    pub feature_dim: usize,
    pub single_agent_mean_us_per_frame: f64,
    pub batch_residents: usize,
    pub batch_frames: usize,
    pub batch_total_ms_per_frame: f64,
    pub batch_per_resident_us_per_frame: f64,
    pub budget_60fps_utilization_pct: f64,
    pub clip_switches_demo: usize,
    pub max_joint_delta_deg: f64,
}

/// Build a desired future trajectory query from forward speed, lateral speed, and yaw rate.
pub fn build_steering_query(fwd_mps: f64, lat_mps: f64, yaw_rate_rad_s: f64) -> MotionQuery {
    let mut future_traj = [[0.0; 4]; 3];
    for (k, &t_s) in [20.0 / 60.0, 40.0 / 60.0, 1.0].iter().enumerate() {
        let yaw = yaw_rate_rad_s * t_s;
        let d = arc_displacement(0.0, lat_mps, fwd_mps, yaw_rate_rad_s, t_s);
        future_traj[k] = [d.x, d.z, yaw.sin(), yaw.cos()];
    }
    MotionQuery {
        future_traj,
        desired_speed_mps: fwd_mps,
        desired_lat_mps: lat_mps,
        desired_yaw_rate_rad_s: yaw_rate_rad_s,
    }
}

/// Use the export's exact steering sequence and controller settings in
/// the single-agent benchmark. Prepare queries outside the timed loop.
pub(crate) fn demo_playback() -> (MotionMatchingController, Vec<MotionQuery>) {
    let total = 360usize;
    let fps = 60.0;
    let ctrl = MotionMatchingController::new(Vec3::ZERO, 0.0, 0.102);
    let mut queries = Vec::with_capacity(total);

    for f in 1..=total {
        let t = ((f - 1) as f64) / fps;
        // Rich 8-way continuous steering choreography:
        let query = if t < 0.35 {
            build_steering_query(0.0, 0.0, 0.0)
        } else if t < 1.35 {
            let ramp = min_jerk_window(t, 0.35, 0.65);
            build_steering_query(1.20 * ramp, 0.0, 0.0)
        } else if t < 2.25 {
            // Diagonal front-left + gentle curve
            build_steering_query(1.05, 0.50, 0.55)
        } else if t < 3.05 {
            // Crisp 180° Motion-Matched Pivot!
            let env = min_jerk_window(t, 2.25, 2.40) * (1.0 - min_jerk_window(t, 2.85, 3.05));
            // 0.45 s hold plus half each of the 0.15/0.20 s ramps.
            build_steering_query(lerp(1.10, 0.55, env), 0.0, (PI / 0.625) * env)
        } else if t < 3.85 {
            // Wuxia forward approach lunge
            build_steering_query(1.55, 0.0, 0.0)
        } else if t < 4.75 {
            // Lateral evasive sidestep right -> left
            let lat = if t < 4.30 { -0.90 } else { 0.90 };
            build_steering_query(0.55, lat, 0.0)
        } else if t < 5.45 {
            // Decelerate to stop
            let w = 1.0 - min_jerk_window(t, 4.75, 5.30);
            build_steering_query(1.10 * w, 0.0, 0.0)
        } else {
            build_steering_query(0.0, 0.0, 0.0)
        };
        queries.push(query);
    }
    (ctrl, queries)
}

/// Benchmark single-agent AND 1,000-resident batch Holden Motion Matching latency.
pub fn benchmark_motion_matching(
    db: &MotionDatabase,
    num_residents: usize,
    batch_frames: usize,
) -> MotionMatchingBenchmark {
    let (mut single, demo_queries) = demo_playback();
    let mut sink = 0.0_f64;
    let t_s0 = Instant::now();
    for (i, q) in demo_queries.iter().enumerate() {
        let fr = single.step(db, q, i + 1);
        sink += fr.l_knee_flex_deg;
    }
    let single_us = t_s0.elapsed().as_secs_f64() * 1e6 / demo_queries.len() as f64;

    // 2. 1,000-resident batch benchmark (staggered search intervals just like a live Song crowd!)
    let mut residents: Vec<MotionMatchingController> = (0..num_residents)
        .map(|r| {
            let mut c = MotionMatchingController::new(
                Vec3::new((r % 32) as f64 * 1.5, 0.0, (r / 32) as f64 * 1.5),
                (r as f64) * 0.17,
                0.115,
            );
            // Stagger initial search phase across residents so crowd workload is uniform per frame
            c.frame_counter = r % c.search_interval_frames;
            c
        })
        .collect();

    let queries = [
        build_steering_query(1.15, 0.0, 0.0),
        build_steering_query(1.05, 0.45, 0.25),
        build_steering_query(1.05, -0.45, -0.25),
        build_steering_query(0.45, 0.85, 0.0),
        build_steering_query(0.0, 0.0, 0.0),
        build_steering_query(1.10, 0.0, -0.90),
    ];

    let t_b0 = Instant::now();
    for f in 0..batch_frames {
        for (ri, ctrl) in residents.iter_mut().enumerate() {
            let q = &queries[(ri + f / 15) % queries.len()];
            let fr = ctrl.step(db, q, f + 1);
            sink += fr.pelvis_pos.y * 1e-9;
        }
    }
    let batch_total_s = t_b0.elapsed().as_secs_f64();
    // Prevent dead-code elimination without side effects
    assert!(sink.is_finite());

    let batch_ms_per_frame = (batch_total_s * 1000.0) / (batch_frames.max(1) as f64);
    let batch_per_resident_us = (batch_ms_per_frame * 1000.0) / (num_residents.max(1) as f64);
    let budget_60fps_utilization_pct = (batch_ms_per_frame / 16.6667) * 100.0;

    MotionMatchingBenchmark {
        num_clips: db.clips.len(),
        database_frames: db.norm_features.len(),
        feature_dim: FEATURE_DIM,
        single_agent_mean_us_per_frame: single_us,
        batch_residents: num_residents,
        batch_frames,
        batch_total_ms_per_frame: batch_ms_per_frame,
        batch_per_resident_us_per_frame: batch_per_resident_us,
        budget_60fps_utilization_pct,
        clip_switches_demo: single.clip_switch_count,
        max_joint_delta_deg: single.max_joint_delta_deg,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unbiased_search_matches_exhaustive_distance() {
        let db = MotionDatabase::build_default_8way(GaitRigParams::song_hero_27j());
        for mut q in db.norm_features.iter().step_by(47).copied() {
            q[0] += 0.01;
            let exact = db
                .norm_features
                .iter()
                .map(|p| squared_dist(p, &q))
                .fold(f64::INFINITY, f64::min);
            for continuation in [None, Some(usize::MAX)] {
                let (i, cost) = db.search(&q, continuation);
                assert_eq!(cost, exact);
                assert_eq!(cost, squared_dist(&db.norm_features[i], &q));
            }
        }
    }

    #[test]
    fn skipped_search_advances_through_playback_only_tail() {
        let db = MotionDatabase::build_default_8way(GaitRigParams::song_hero_27j());
        let ci = db.clips.iter().position(|c| !c.looping).unwrap();
        let n = db.clips[ci].frames.len();
        let mut ctrl = MotionMatchingController::new(Vec3::ZERO, 0.0, 0.102);
        ctrl.initialized = true;
        ctrl.cur_clip = ci;
        ctrl.cur_frame = n - 13;
        ctrl.cur_global_idx = db.feature_index(ci, ctrl.cur_frame).unwrap();
        ctrl.search_interval_frames = 64;
        ctrl.frame_counter = 1;
        let q = build_steering_query(1.0, 0.0, 0.0);
        for i in n - 12..n {
            assert!(db.feature_index(ci, i).is_none());
            let frame = ctrl.step(&db, &q, i + 1);
            assert_eq!(frame.matched_clip_frame, Some(i));
        }
        assert_eq!(ctrl.clip_switch_count, 0);
    }

    #[test]
    fn straight_walk_strafe_and_in_place_turn_follow_the_requested_axes() {
        let db = MotionDatabase::build_default_8way(GaitRigParams::song_hero_27j());
        for (forward, side, yaw) in [
            (1.10, 0.0, 0.0),
            (0.25, 0.0, 0.0),
            (0.0, -0.60, 0.0),
            (0.0, 0.60, 0.0),
            (0.0, 0.0, 1.0),
        ] {
            let mut ctrl = MotionMatchingController::new(Vec3::ZERO, 0.0, 0.102);
            let query = build_steering_query(forward, side, yaw);
            for i in 1..=720 {
                let f = ctrl.step(&db, &query, i);
                if forward > 0.0 {
                    assert_eq!(f.matched_clip, Some("walk_fwd"));
                }
            }
            assert_eq!(ctrl.clip_switch_count, 0, "{query:?}");
            let pos = ctrl.root_pos;
            if forward > 0.0 {
                assert!(pos.z > 2.8 && pos.x.abs() < 1e-5, "{pos:?}");
            } else if side != 0.0 {
                assert!(pos.x * side.signum() > 4.0 && pos.z.abs() < 1e-5, "{pos:?}");
            } else {
                assert!(pos.len() < 1e-5 && ctrl.root_yaw.abs() > 0.3, "{pos:?}");
            }
        }
    }

    #[test]
    fn braking_at_any_point_in_the_stride_reaches_double_support() {
        let db = MotionDatabase::build_default_8way(GaitRigParams::song_hero_27j());
        let stop = build_steering_query(0.0, 0.0, 0.0);
        for (forward, side, yaw) in [
            (1.10, 0.0, 0.0),
            (1.0, 0.55, 0.0),
            (0.45, 0.90, 0.0),
            (1.0, 0.0, 0.95),
            (1.45, 0.0, 0.0),
            (0.52, 0.0, 3.33),
            (0.0, -0.60, 0.0),
            (0.0, 0.0, 1.0),
            (0.25, 0.0, 0.0),
        ] {
            let mut ctrl = MotionMatchingController::new(Vec3::ZERO, 0.0, 0.102);
            let query = build_steering_query(forward, side, yaw);
            for i in 1..=225 {
                ctrl.step(&db, &query, i);
                let mut braking = ctrl.clone();
                let settled = (1..=60).any(|dt| {
                    let f = braking.step(&db, &stop, i + dt);
                    assert!(f.l_stance || f.r_stance);
                    f.l_stance && f.r_stance && f.walk_weight < 0.001 && f.root_speed_mps < 0.001
                });
                assert!(settled, "failed to stop from {query:?} at frame {i}");
            }
        }
    }

    #[test]
    fn measured_joint_step_uses_final_ik_and_contact_locks() {
        let db = MotionDatabase::build_default_8way(GaitRigParams::song_hero_27j());
        let (demo, _, max_step) = crate::scenarios::build_motion_matching_8way_demo(&db);
        let mut observed = 0.0_f64;
        for pair in demo.frames.windows(2) {
            let (a, b) = (pack_pose_dofs(&pair[0]), pack_pose_dofs(&pair[1]));
            for i in 3..34 {
                observed = observed.max(wrap_angle_deg(b[i] - a[i]).abs());
            }
        }
        assert_eq!(observed, max_step);
    }
}
