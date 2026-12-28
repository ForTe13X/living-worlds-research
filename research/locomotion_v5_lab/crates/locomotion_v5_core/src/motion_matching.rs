//! Holden-Style Feature-Space 8-Way Motion Matching + Critically-Damped C1 Inertialization
//! (Dead Blending) + World-Space Foot-Contact Lock + 1,000-Resident Batch Benchmark.

use crate::gait_solver::{
    rigidly_align_foot_to_ankle, solve_rigid_leg_ik, FootRockerPhase, GaitFrame, GaitRigParams,
    LivingGaitSolver, SteeringSample,
};
use crate::math::{
    clamp, lerp, min_jerk_window, wrap_angle_deg, wrap_angle_rad, CriticallyDampedOffset,
    CriticallyDampedTracker, Vec3,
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
    blocks: Vec<FeatureBlock>,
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
                    let yaw_rate = (PI / 0.62) * pivot_env;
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
        let mut raw_features = Vec::new();
        for (ci, clip) in clips.iter().enumerate() {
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
        let mut blocks = Vec::new();
        let mut start = 0;
        while start < norm_features.len() {
            let end = (start + block_size).min(norm_features.len());
            let mut min_f = [f64::INFINITY; FEATURE_DIM];
            let mut max_f = [f64::NEG_INFINITY; FEATURE_DIM];
            for feat in &norm_features[start..end] {
                for d in 0..FEATURE_DIM {
                    min_f[d] = min_f[d].min(feat[d]);
                    max_f[d] = max_f[d].max(feat[d]);
                }
            }
            blocks.push(FeatureBlock {
                start_idx: start,
                end_idx: end,
                min_f,
                max_f,
            });
            start = end;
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
        }
    }

    /// Normalize a raw 27-D query feature vector into weighted database space.
    #[inline]
    pub fn normalize_query(&self, raw: &[f64; FEATURE_DIM]) -> [f64; FEATURE_DIM] {
        normalize_feature(raw, &self.feat_mean, &self.feat_inv_std, &self.feat_weights)
    }

    /// AABB-pruned nearest-neighbor Motion Matching search returning `(global_idx, squared_cost)`.
    pub fn search(
        &self,
        norm_query: &[f64; FEATURE_DIM],
        cur_global_idx: Option<usize>,
    ) -> (usize, f64) {
        let mut best_idx = cur_global_idx
            .unwrap_or(0)
            .min(self.norm_features.len().saturating_sub(1));
        // Evaluate current continuation first with mild continuity bias (prevents unnecessary micro-switches!)
        let mut best_cost = squared_dist(norm_query, &self.norm_features[best_idx]) * 0.88;

        for blk in &self.blocks {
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
                let c = squared_dist(norm_query, &self.norm_features[idx]);
                if c < best_cost {
                    best_cost = c;
                    best_idx = idx;
                }
            }
        }
        (best_idx, best_cost)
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

fn extract_clip_feature(clip: &MotionClip, fi: usize) -> [f64; FEATURE_DIM] {
    let n = clip.frames.len();
    let cur = &clip.frames[fi];
    let yaw = cur.root_yaw_deg.to_radians();
    let mut feat = [0.0; FEATURE_DIM];

    // 1. Future 20 / 40 / 60 tick trajectory (dx, dz, fx, fz) in current local space
    for (k, &horizon) in [20usize, 40, 60].iter().enumerate() {
        let (dx, dz, dyaw) = if clip.looping {
            // Integrate deltas seamlessly across loop wrap
            let mut px = 0.0_f64;
            let mut pz = 0.0_f64;
            let mut pyaw = 0.0_f64;
            for step in 0..horizon {
                let idx = (fi + step) % n;
                let (lx, lz, ly) = clip.root_deltas[idx];
                let (s, c) = pyaw.sin_cos();
                px += lx * c + lz * s;
                pz += -lx * s + lz * c;
                pyaw = wrap_angle_rad(pyaw + ly);
            }
            (px, pz, pyaw)
        } else {
            let tgt = (fi + horizon).min(n - 1);
            let f_t = &clip.frames[tgt];
            let loc = world_to_local_xz(cur.root_pos, yaw, f_t.root_pos);
            let dyaw = wrap_angle_rad(f_t.root_yaw_deg.to_radians() - yaw);
            (loc.x, loc.z, dyaw)
        };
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
    let prev_i = if fi > 0 {
        fi - 1
    } else if clip.looping {
        n - 1
    } else {
        0
    };
    let prv = &clip.frames[prev_i];
    let inv_dt = clip.fps;
    let lv_w = cur.l_ankle_pos.sub(prv.l_ankle_pos).scale(inv_dt);
    let rv_w = cur.r_ankle_pos.sub(prv.r_ankle_pos).scale(inv_dt);
    let hv_w = cur.pelvis_pos.sub(prv.pelvis_pos).scale(inv_dt);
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

/// Runtime 8-Way Motion Matching Controller with Critically-Damped C1 Inertialization
/// (`tau = 115 ms`) and Zero-Skate World-Space Foot Lock!
#[derive(Debug, Clone)]
pub struct MotionMatchingController {
    pub root_pos: Vec3,
    pub root_yaw: f64,
    pub cur_clip: usize,
    pub cur_frame: usize,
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

    // World-space foot contact locks across clip switches!
    l_locked_anchor: Option<Vec3>,
    r_locked_anchor: Option<Vec3>,
    prev_l_ankle_w: Option<Vec3>,
    prev_r_ankle_w: Option<Vec3>,
    prev_l_pt: Option<Vec3>,
    prev_r_pt: Option<Vec3>,
    prev_l_stance: bool,
    prev_r_stance: bool,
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
            l_locked_anchor: None,
            r_locked_anchor: None,
            prev_l_ankle_w: None,
            prev_r_ankle_w: None,
            prev_l_pt: None,
            prev_r_pt: None,
            prev_l_stance: true,
            prev_r_stance: true,
        }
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
        let src_yaw = src_cur.root_yaw_deg.to_radians();

        // Build 27-D runtime query feature vector from desired trajectory + current pose feet/hip!
        let mut raw_q = [0.0; FEATURE_DIM];
        for k in 0..3 {
            raw_q[k * 4] = query.future_traj[k][0];
            raw_q[k * 4 + 1] = query.future_traj[k][1];
            raw_q[k * 4 + 2] = query.future_traj[k][2];
            raw_q[k * 4 + 3] = query.future_traj[k][3];
        }
        let l_loc = world_to_local_xz(src_cur.root_pos, src_yaw, src_cur.l_ankle_pos);
        let r_loc = world_to_local_xz(src_cur.root_pos, src_yaw, src_cur.r_ankle_pos);
        raw_q[12] = l_loc.x;
        raw_q[13] = l_loc.y;
        raw_q[14] = l_loc.z;
        raw_q[15] = r_loc.x;
        raw_q[16] = r_loc.y;
        raw_q[17] = r_loc.z;
        let cur_feat = db.norm_features[self.cur_global_idx];
        // Re-use local foot velocity cues from current database frame + desired hip velocity
        let prev_i = self.cur_frame.saturating_sub(1);
        let prv = &cur_clip_ref.frames[prev_i];
        let lv = world_to_local_xz(
            Vec3::ZERO,
            src_yaw,
            src_cur.l_ankle_pos.sub(prv.l_ankle_pos).scale(db.fps),
        );
        let rv = world_to_local_xz(
            Vec3::ZERO,
            src_yaw,
            src_cur.r_ankle_pos.sub(prv.r_ankle_pos).scale(db.fps),
        );
        raw_q[18] = lv.x;
        raw_q[19] = lv.y;
        raw_q[20] = lv.z;
        raw_q[21] = rv.x;
        raw_q[22] = rv.y;
        raw_q[23] = rv.z;
        raw_q[24] = query.desired_lat_mps;
        raw_q[25] = 0.0;
        raw_q[26] = query.desired_speed_mps;

        let norm_q = db.normalize_query(&raw_q);
        let t0 = Instant::now();
        let (best_gidx, best_cost) = if !self.initialized
            || self
                .frame_counter
                .is_multiple_of(self.search_interval_frames)
        {
            db.search(&norm_q, Some(self.cur_global_idx))
        } else {
            (self.cur_global_idx, squared_dist(&norm_q, &cur_feat))
        };
        let search_us = t0.elapsed().as_secs_f64() * 1e6;

        let (best_clip, best_frame) = db.frame_index[best_gidx];
        let mut switched = self.initialized
            && (best_clip != self.cur_clip || best_frame.abs_diff(self.cur_frame) > 4);

        let mut next_clip = best_clip;
        let mut next_frame = best_frame;
        if self.initialized && !switched {
            let clip = &db.clips[self.cur_clip];
            if self.cur_frame + 1 < clip.frames.len() {
                next_clip = self.cur_clip;
                next_frame = self.cur_frame + 1;
            } else if clip.looping {
                next_clip = self.cur_clip;
                next_frame = 0;
                // Trigger C1 inertialization smoothly across loop boundary!
                switched = true;
            } else {
                next_clip = self.cur_clip;
                next_frame = clip.frames.len() - 1;
            }
        }

        if !self.initialized {
            self.cur_clip = best_clip;
            self.cur_frame = best_frame;
            self.cur_global_idx = best_gidx;
        } else if switched {
            // Trigger C1 Critically-Damped Inertialization (Dead Blending)!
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
                let pos_off = if is_linear {
                    self.prev_out_dofs[d] - new_dofs[d]
                } else {
                    wrap_angle_deg(self.prev_out_dofs[d] - new_dofs[d])
                };
                self.offsets[d].reset(
                    pos_off,
                    clamp(self.prev_out_vel[d] - target_v, -v_lim, v_lim),
                );
            }
            self.cur_clip = next_clip;
            self.cur_frame = next_frame;
            if let Some(pos) = db
                .frame_index
                .iter()
                .position(|&(c, f)| c == self.cur_clip && f == self.cur_frame)
            {
                self.cur_global_idx = pos;
            }
            if best_clip != next_clip || best_frame == next_frame {
                self.clip_switch_count += 1;
            }
        } else {
            self.cur_clip = next_clip;
            self.cur_frame = next_frame;
            if let Some(pos) = db
                .frame_index
                .iter()
                .position(|&(c, f)| c == self.cur_clip && f == self.cur_frame)
            {
                self.cur_global_idx = pos;
            }
        }

        // Advance world root using C2-smoothed matched clip root velocity (eliminates step-function jerk at switches!)
        let active_clip = &db.clips[self.cur_clip];
        let (dlx, dlz, dlyaw) = active_clip.root_deltas[self.cur_frame];
        let raw_vx = dlx * db.fps;
        let raw_vz = dlz * db.fps;
        let raw_vyaw = clamp(
            lerp(dlyaw * db.fps, query.desired_yaw_rate_rad_s, 0.35),
            -4.0,
            4.0,
        );
        let smooth_vx = self.root_vx_tracker.step(raw_vx, dt, 0.052);
        let smooth_vz = self.root_vz_tracker.step(raw_vz, dt, 0.052);
        let smooth_vyaw = self.root_vyaw_tracker.step(raw_vyaw, dt, 0.052);
        let eff_dyaw = clamp(smooth_vyaw * dt, -0.070, 0.070);
        self.root_yaw = wrap_angle_rad(self.root_yaw + eff_dyaw);
        let fwd = Vec3::new(self.root_yaw.sin(), 0.0, self.root_yaw.cos());
        let left = Vec3::new(self.root_yaw.cos(), 0.0, -self.root_yaw.sin());
        self.root_pos = self
            .root_pos
            .add(left.scale(smooth_vx * dt))
            .add(fwd.scale(smooth_vz * dt));

        // Step C1 inertialization springs & reconstruct smoothly blended output pose!
        let src = &active_clip.frames[self.cur_frame];
        let src_dofs = pack_pose_dofs(src);
        let mut out_dofs = [0.0; POSE_DOF_COUNT];
        for d in 0..POSE_DOF_COUNT {
            self.offsets[d].step(dt, self.inertialize_tau_s);
            out_dofs[d] = src_dofs[d] + self.offsets[d].x;
        }

        if self.initialized {
            // Track maximum angular jump per frame across joint angle channels [3..34] (must stay << 45°/frame!)
            for (d, &val) in out_dofs.iter().enumerate().take(34).skip(3) {
                let delta = wrap_angle_deg(val - self.prev_out_dofs[d]).abs();
                self.max_joint_delta_deg = self.max_joint_delta_deg.max(delta);
            }
            for (d, &val) in out_dofs.iter().enumerate() {
                self.prev_out_vel[d] = (val - self.prev_out_dofs[d]) * db.fps;
            }
        }
        self.prev_out_dofs = out_dofs;
        self.initialized = true;
        self.frame_counter += 1;

        // Reconstruct world-space frame with C1-inertialized foot positions, strict zero-skate lock,
        // and EXACT rigid 2-bone analytical leg IK (zero overstretch, zero positional pops!)
        let mut out = reconstruct_world_frame(
            &db.rig,
            src,
            &out_dofs,
            self.root_pos,
            self.root_yaw,
            out_frame_idx,
            (out_frame_idx.saturating_sub(1) as f64) * dt,
        );

        let l1 = db.rig.thigh_len;
        let l2 = db.rig.shin_len;
        let max_leg_reach = (l1 + l2) * 0.992;

        // World-space zero-skate lock with strict ergonomic reach guard, C1 release, AND zero floating stance (>2mm)!
        let lock_foot = |in_stance: &mut bool,
                         anchor: &mut Option<Vec3>,
                         prev_ank_w: &mut Option<Vec3>,
                         prev_pt: &mut Option<Vec3>,
                         prev_st: &mut bool,
                         hip_pos: Vec3,
                         ankle: &mut Vec3,
                         heel: &mut Vec3,
                         ball: &mut Vec3,
                         toe: &mut Vec3,
                         foot_off_idx: usize,
                         offsets: &mut [CriticallyDampedOffset; POSE_DOF_COUNT],
                         root_pos: Vec3,
                         root_yaw: f64|
         -> f64 {
            let smooth_release_to_swing =
                |prev_ank: Vec3,
                 cur_ank: &mut Vec3,
                 heel: &mut Vec3,
                 ball: &mut Vec3,
                 toe: &mut Vec3,
                 offsets: &mut [CriticallyDampedOffset; POSE_DOF_COUNT]| {
                    // Transfer the exact positional discrepancy into C1 inertialization offsets so
                    // releasing from a locked stance anchor into swing NEVER jumps a single frame!
                    let loc_prev = world_to_local_xz(root_pos, root_yaw, prev_ank);
                    let loc_cur = world_to_local_xz(root_pos, root_yaw, *cur_ank);
                    let loc_err = loc_prev.sub(loc_cur);
                    offsets[foot_off_idx].reset(offsets[foot_off_idx].x + loc_err.x, 0.0);
                    offsets[foot_off_idx + 1].reset(offsets[foot_off_idx + 1].x + loc_err.y, 0.0);
                    offsets[foot_off_idx + 2].reset(offsets[foot_off_idx + 2].x + loc_err.z, 0.0);
                    // Keep ankle smoothly bounded within 35 mm of `prev_ank` on the release tick
                    let v_step = cur_ank.sub(prev_ank);
                    let target_ank = if v_step.len() > 0.032 {
                        prev_ank.add(v_step.normalized_or(Vec3::ZERO).scale(0.032))
                    } else {
                        *cur_ank
                    };
                    let d = target_ank.sub(*cur_ank);
                    *cur_ank = target_ank;
                    *heel = heel.add(d);
                    *ball = ball.add(d);
                    *toe = toe.add(d);
                };

            // If inertialized foot is still airborne (>2 mm above ground), it has NOT touched down yet -> swing!
            let min_foot_y_now = heel.y.min(ball.y).min(toe.y);
            if *in_stance && min_foot_y_now > 0.002 {
                if !*prev_st {
                    // Wait until foot descends cleanly within 2 mm of ground before reporting grounded stance!
                    *in_stance = false;
                } else {
                    // Already grounded stance foot: seat sole flush onto y=0.000 (zero floating stance!)
                    let drop = Vec3::new(0.0, -min_foot_y_now, 0.0);
                    *ankle = ankle.add(drop);
                    *heel = heel.add(drop);
                    *ball = ball.add(drop);
                    *toe = toe.add(drop);
                }
            }

            if *in_stance {
                // Ensure grounded stance foot sits flush on ground (`min_y == 0.000`)!
                let mf_y = heel.y.min(ball.y).min(toe.y);
                if mf_y > 0.0001 {
                    let drop = Vec3::new(0.0, -mf_y, 0.0);
                    *ankle = ankle.add(drop);
                    *heel = heel.add(drop);
                    *ball = ball.add(drop);
                    *toe = toe.add(drop);
                }
                // On fresh touchdown after swing/switch, clamp initial touchdown step <= 44 mm before locking anchor!
                if !*prev_st {
                    if let Some(prev_a) = *prev_ank_w {
                        let dv = ankle.sub(prev_a);
                        if dv.len() > 0.044 {
                            let clamped = prev_a.add(dv.normalized_or(Vec3::ZERO).scale(0.044));
                            let d = clamped.sub(*ankle);
                            *ankle = clamped;
                            *heel = heel.add(d);
                            *ball = ball.add(d);
                            *toe = toe.add(d);
                        }
                    }
                    *anchor = Some(*ball);
                }
                let anc = *anchor.get_or_insert(*ball);
                let shift = Vec3::new(anc.x - ball.x, 0.0, anc.z - ball.z);
                let cand_ankle = ankle.add(shift);
                if cand_ankle.sub(hip_pos).len() > max_leg_reach {
                    let prev_a = prev_ank_w.unwrap_or(cand_ankle);
                    *in_stance = false;
                    *anchor = None;
                    smooth_release_to_swing(prev_a, ankle, heel, ball, toe, offsets);
                    *prev_ank_w = Some(*ankle);
                    *prev_pt = Some(*ball);
                    *prev_st = false;
                    return 0.0;
                }
                *ankle = cand_ankle;
                *heel = heel.add(shift);
                *ball = ball.add(shift);
                *toe = toe.add(shift);
                let sk = if *prev_st {
                    prev_pt
                        .map(|p| Vec3::new(ball.x - p.x, 0.0, ball.z - p.z).len() * 1000.0)
                        .unwrap_or(0.0)
                } else {
                    0.0
                };
                *prev_ank_w = Some(*ankle);
                *prev_pt = Some(*ball);
                *prev_st = true;
                sk
            } else {
                if *prev_st {
                    if let Some(prev_a) = *prev_ank_w {
                        smooth_release_to_swing(prev_a, ankle, heel, ball, toe, offsets);
                    }
                } else if let Some(prev_a) = *prev_ank_w {
                    // Guard against residual step > 48 mm/fr on rapid 180-deg pivot turns
                    let dv = ankle.sub(prev_a);
                    if dv.len() > 0.048 {
                        let clamped = prev_a.add(dv.normalized_or(Vec3::ZERO).scale(0.048));
                        let d = clamped.sub(*ankle);
                        *ankle = clamped;
                        *heel = heel.add(d);
                        *ball = ball.add(d);
                        *toe = toe.add(d);
                    }
                }
                *anchor = None;
                *prev_ank_w = Some(*ankle);
                *prev_pt = Some(*ball);
                *prev_st = false;
                0.0
            }
        };

        out.l_skate_mm = lock_foot(
            &mut out.l_stance,
            &mut self.l_locked_anchor,
            &mut self.prev_l_ankle_w,
            &mut self.prev_l_pt,
            &mut self.prev_l_stance,
            out.l_hip_pos,
            &mut out.l_ankle_pos,
            &mut out.l_heel_pos,
            &mut out.l_ball_pos,
            &mut out.l_toe_pos,
            34,
            &mut self.offsets,
            self.root_pos,
            self.root_yaw,
        );
        out.r_skate_mm = lock_foot(
            &mut out.r_stance,
            &mut self.r_locked_anchor,
            &mut self.prev_r_ankle_w,
            &mut self.prev_r_pt,
            &mut self.prev_r_stance,
            out.r_hip_pos,
            &mut out.r_ankle_pos,
            &mut out.r_heel_pos,
            &mut out.r_ball_pos,
            &mut out.r_toe_pos,
            37,
            &mut self.offsets,
            self.root_pos,
            self.root_yaw,
        );

        // Final EXACT rigid 2-bone analytical leg IK from exported hips to locked/inertialized ankles!
        // Guarantees thigh & shin bone lengths exact to <0.01 mm and reported == geometric knee angle!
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

        // Final invariant check: never report `stance == true` if rigid leg IK pulled the sole > 2 mm off the ground!
        let l_min_y = out.l_heel_pos.y.min(out.l_ball_pos.y).min(out.l_toe_pos.y);
        if out.l_stance && l_min_y > 0.002 {
            out.l_stance = false;
            out.l_rocker = FootRockerPhase::Swing;
            out.l_skate_mm = 0.0;
            self.l_locked_anchor = None;
            self.prev_l_stance = false;
        }
        let r_min_y = out.r_heel_pos.y.min(out.r_ball_pos.y).min(out.r_toe_pos.y);
        if out.r_stance && r_min_y > 0.002 {
            out.r_stance = false;
            out.r_rocker = FootRockerPhase::Swing;
            out.r_skate_mm = 0.0;
            self.r_locked_anchor = None;
            self.prev_r_stance = false;
        }

        // Keep prev_out_dofs synchronized with actual solved ankle local positions for next switch!
        let l_loc_final = world_to_local_xz(self.root_pos, self.root_yaw, out.l_ankle_pos);
        let r_loc_final = world_to_local_xz(self.root_pos, self.root_yaw, out.r_ankle_pos);
        self.prev_out_dofs[34] = l_loc_final.x;
        self.prev_out_dofs[35] = l_loc_final.y;
        self.prev_out_dofs[36] = l_loc_final.z;
        self.prev_out_dofs[37] = r_loc_final.x;
        self.prev_out_dofs[38] = r_loc_final.y;
        self.prev_out_dofs[39] = r_loc_final.z;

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
    root_pos: Vec3,
    root_yaw: f64,
    frame_idx: usize,
    time_s: f64,
) -> GaitFrame {
    let src_yaw = src.root_yaw_deg.to_radians();
    let fwd = Vec3::new(root_yaw.sin(), 0.0, root_yaw.cos());
    let left = Vec3::new(root_yaw.cos(), 0.0, -root_yaw.sin());

    let map_pt = |p: Vec3| -> Vec3 {
        let loc = world_to_local_xz(src.root_pos, src_yaw, p);
        Vec3::new(
            root_pos.x + left.x * loc.x + fwd.x * loc.z,
            loc.y.max(0.0),
            root_pos.z + left.z * loc.x + fwd.z * loc.z,
        )
    };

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

    let l_ank_src_w = map_pt(src.l_ankle_pos);
    let r_ank_src_w = map_pt(src.r_ankle_pos);
    let (l_heel, l_ball, l_toe) = rigidly_align_foot_to_ankle(
        l_ank_src_w,
        l_ank_in,
        map_pt(src.l_heel_pos),
        map_pt(src.l_ball_pos),
        map_pt(src.l_toe_pos),
    );
    let (r_heel, r_ball, r_toe) = rigidly_align_foot_to_ankle(
        r_ank_src_w,
        r_ank_in,
        map_pt(src.r_heel_pos),
        map_pt(src.r_ball_pos),
        map_pt(src.r_toe_pos),
    );

    // Recompute ENTIRE upper-body FK chain (spine -> thorax -> neck -> head -> shoulders -> elbows -> wrists)
    // directly from the C1-inertialized pelvis, torso, and arm angles! Guarantees rigid arm bone lengths AND
    // completely eliminates clip-switch wrist teleports (< 35 mm/fr @ 60 fps)!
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
        let fa_inward = (sh_abd_deg * 0.45).to_radians();
        let fa_dir = thorax_up
            .scale(-fa_pitch.cos() * fa_inward.cos())
            .add(thorax_fwd.scale(fa_pitch.sin()))
            .add(thorax_left.scale(side * fa_inward.sin()))
            .normalized_or(Vec3::new(0.0, -1.0, 0.0));
        let wrist = elbow.add(fa_dir.scale(rig.forearm_len));
        (elbow, wrist)
    };
    let l_sh_abd = 6.2 + 1.2 * (dofs[26] / 20.0).abs();
    let r_sh_abd = 6.2 + 1.2 * (dofs[29] / 20.0).abs();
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
    out.l_knee_pos = map_pt(src.l_knee_pos);
    out.l_ankle_pos = l_ank_in;
    out.l_heel_pos = l_heel;
    out.l_ball_pos = l_ball;
    out.l_toe_pos = l_toe;
    out.r_hip_pos = r_hip_pos;
    out.r_knee_pos = map_pt(src.r_knee_pos);
    out.r_ankle_pos = r_ank_in;
    out.r_heel_pos = r_heel;
    out.r_ball_pos = r_ball;
    out.r_toe_pos = r_toe;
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
    out.l_mtp_toe_deg = dofs[24].max(0.0);
    out.r_mtp_toe_deg = dofs[25].max(0.0);
    out.l_shoulder_pitch_deg = dofs[26];
    out.l_elbow_flex_deg = dofs[27];
    out.l_wrist_flex_deg = dofs[28];
    out.r_shoulder_pitch_deg = dofs[29];
    out.r_elbow_flex_deg = dofs[30];
    out.r_wrist_flex_deg = dofs[31];
    out.centripetal_roll_deg = dofs[32];
    out.eye_world_yaw_deg = dofs[33];

    // Ensure rocker enums stay consistent with stance booleans
    if !out.l_stance {
        out.l_rocker = FootRockerPhase::Swing;
    }
    if !out.r_stance {
        out.r_rocker = FootRockerPhase::Swing;
    }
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
        let mut px = 0.0_f64;
        let mut pz = 0.0_f64;
        let mut yaw = 0.0_f64;
        let steps = 12;
        let h = t_s / (steps as f64);
        for _ in 0..steps {
            let (s, c) = yaw.sin_cos();
            px += (lat_mps * c + fwd_mps * s) * h;
            pz += (-lat_mps * s + fwd_mps * c) * h;
            yaw = wrap_angle_rad(yaw + yaw_rate_rad_s * h);
        }
        future_traj[k] = [px, pz, yaw.sin(), yaw.cos()];
    }
    MotionQuery {
        future_traj,
        desired_speed_mps: fwd_mps,
        desired_lat_mps: lat_mps,
        desired_yaw_rate_rad_s: yaw_rate_rad_s,
    }
}

/// Benchmark single-agent AND 1,000-resident batch Holden Motion Matching latency.
pub fn benchmark_motion_matching(
    db: &MotionDatabase,
    num_residents: usize,
    batch_frames: usize,
) -> MotionMatchingBenchmark {
    // 1. Single-agent benchmark (360 frames @ 60 Hz)
    let mut single = MotionMatchingController::new(Vec3::ZERO, 0.0, 0.115);
    let q_fwd = build_steering_query(1.15, 0.0, 0.0);
    let q_turn = build_steering_query(1.05, 0.0, 0.95);
    let q_strafe = build_steering_query(0.45, 0.85, 0.0);

    let t_s0 = Instant::now();
    let single_iters = 360usize;
    let mut sink = 0.0_f64;
    for i in 0..single_iters {
        let q = match (i / 60) % 3 {
            0 => &q_fwd,
            1 => &q_turn,
            _ => &q_strafe,
        };
        let fr = single.step(db, q, i + 1);
        sink += fr.l_knee_flex_deg;
    }
    let single_us = (t_s0.elapsed().as_secs_f64() * 1e6) / (single_iters as f64);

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
