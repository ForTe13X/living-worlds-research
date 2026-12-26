//! Safe Dual-GPU Heterogeneous Exploration Harness:
//!   - NVIDIA GeForce RTX 4090 (Discrete Ada Lovelace, 24 GB GDDR6X, PCIe 4.0 x4 OCuLink)
//!   - AMD Radeon 8060S (Integrated Strix Halo RDNA 3.5, 40 CUs, 72.35 GiB DEVICE_LOCAL UMA)
//!
//! HARD SAFETY GUARDRAILS:
//!   - Max buffer allocation <= 128 MiB per adapter (< 0.6% of 4090, < 0.2% of 8060S)
//!   - Every GPU dispatch bounded < 150 ms (zero Windows WDDM TDR risk!)
//!   - Explicit device.poll(Maintain::Wait) + 60 ms cool-down between benchmark stages
//!   - Zero driver/clock/registry mutation; zero disruption to host processes.

use bytemuck::{Pod, Zeroable};
use serde::Serialize;
use std::fs::File;
use std::io::BufWriter;
use std::path::PathBuf;
use std::time::{Duration, Instant};

const WGSL_BW_COPY: &str = r#"
@group(0) @binding(0) var<storage, read> src_buf: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst_buf: array<vec4<f32>>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let n = arrayLength(&src_buf);
    if (idx < n) {
        let v = src_buf[idx];
        dst_buf[idx] = v * vec4<f32>(1.0001, 0.9999, 1.0002, 0.9998) + vec4<f32>(0.001, 0.002, 0.003, 0.004);
    }
}
"#;

// 4 independent vec4 accumulator chains (unlocks true dual-issue FP32 FMA on Ada Lovelace & RDNA 3.5!)
// 64 loops x 8 vec4-FMA x 4 lanes x 2 FLOPs = 4,096 FLOPs/thread!
const WGSL_FP32_ROOFLINE: &str = r#"
@group(0) @binding(0) var<storage, read_write> out_buf: array<vec4<f32>>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let n = arrayLength(&out_buf);
    if (idx >= n) { return; }
    let seed = f32(idx & 255u) * 1e-5;
    var a0 = vec4<f32>(1.0001 + seed, 0.9997, 1.0003, 0.9995);
    var a1 = vec4<f32>(0.9999, 1.0002 + seed, 0.9998, 1.0001);
    var a2 = vec4<f32>(1.0004, 0.9996, 1.0001 + seed, 0.9999);
    var a3 = vec4<f32>(0.9995, 1.0003, 0.9997, 1.0002 + seed);
    let m0 = vec4<f32>(0.99997, 1.00003, 0.99998, 1.00002);
    let m1 = vec4<f32>(1.00001, 0.99999, 1.00002, 0.99998);
    let c0 = vec4<f32>(0.00003, -0.00002, 0.00002, -0.00003);
    let c1 = vec4<f32>(-0.00001, 0.00001, -0.00002, 0.00002);
    for (var k: u32 = 0u; k < 64u; k = k + 1u) {
        a0 = fma(a0, m0, c0);
        a1 = fma(a1, m1, c1);
        a2 = fma(a2, m0, c1);
        a3 = fma(a3, m1, c0);
        a0 = fma(a0, m1, c1);
        a1 = fma(a1, m0, c0);
        a2 = fma(a2, m1, c0);
        a3 = fma(a3, m0, c1);
    }
    out_buf[idx] = (a0 + a1) + (a2 + a3);
}
"#;

// 16x16 workgroup-tiled SGEMM (C = A * B, N x N)
const WGSL_SGEMM: &str = r#"
struct Params { n: u32, _p0: u32, _p1: u32, _p2: u32 }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> mat_a: array<f32>;
@group(0) @binding(2) var<storage, read> mat_b: array<f32>;
@group(0) @binding(3) var<storage, read_write> mat_c: array<f32>;

var<workgroup> tile_a: array<array<f32, 16>, 16>;
var<workgroup> tile_b: array<array<f32, 16>, 16>;

@compute @workgroup_size(16, 16)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let n = params.n;
    let row = gid.y;
    let col = gid.x;
    var acc: f32 = 0.0;
    let num_tiles = n / 16u;
    for (var t: u32 = 0u; t < num_tiles; t = t + 1u) {
        tile_a[lid.y][lid.x] = mat_a[row * n + (t * 16u + lid.x)];
        tile_b[lid.y][lid.x] = mat_b[(t * 16u + lid.y) * n + col];
        workgroupBarrier();
        for (var k: u32 = 0u; k < 16u; k = k + 1u) {
            acc = fma(tile_a[lid.y][k], tile_b[k][lid.x], acc);
        }
        workgroupBarrier();
    }
    if (row < n && col < n) {
        mat_c[row * n + col] = acc;
    }
}
"#;

// Real AFTERLIGHT Live GI Workload: N=512 Patch 5-Bounce Radiosity + 1,152 3D 6-Lobe Ambient Cubes!
const WGSL_AFTERLIGHT_GI: &str = r#"
struct Patch {
    pos_area: vec4<f32>,
    nrm_pad: vec4<f32>,
    alb_pad: vec4<f32>,
    dir_pad: vec4<f32>,
}
@group(0) @binding(0) var<storage, read> patches: array<Patch>;
@group(0) @binding(1) var<storage, read> rad_in: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> rad_out: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> acc_out: array<vec4<f32>>;

@compute @workgroup_size(64)
fn radiosity_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n = arrayLength(&patches);
    if (i >= n) { return; }
    let pi = patches[i];
    let pos_i = pi.pos_area.xyz;
    let nrm_i = pi.nrm_pad.xyz;
    var rsum: f32 = 0.0;
    var inc = vec3<f32>(0.0);
    for (var j: u32 = 0u; j < n; j = j + 1u) {
        if (i == j) { continue; }
        let pj = patches[j];
        let d = pj.pos_area.xyz - pos_i;
        let r2 = dot(d, d) + 0.15;
        let inv_r = inverseSqrt(r2);
        let ci = dot(d, nrm_i) * inv_r;
        let cj = -dot(d, pj.nrm_pad.xyz) * inv_r;
        if (ci > 0.0 && cj > 0.0) {
            let area_j = pj.pos_area.w;
            let fval = (ci * cj * area_j) / (3.14159265 * r2 + area_j);
            rsum += fval;
            inc += rad_in[j].xyz * fval;
        }
    }
    let norm_s = select(1.0, 1.0 / rsum, rsum > 1.0);
    let nxt = inc * norm_s * pi.alb_pad.xyz;
    rad_out[i] = vec4<f32>(nxt, 0.0);
    acc_out[i] = acc_out[i] + vec4<f32>(nxt, 0.0);
}
"#;

const WGSL_AFTERLIGHT_PROBES: &str = r#"
struct Patch {
    pos_area: vec4<f32>,
    nrm_pad: vec4<f32>,
    alb_pad: vec4<f32>,
    dir_pad: vec4<f32>,
}
@group(0) @binding(0) var<storage, read> patches: array<Patch>;
@group(0) @binding(1) var<storage, read> total_rad: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> probe_pos: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out_cubes: array<vec4<f32>>; // 6 vec4 per probe

@compute @workgroup_size(64)
fn bake_probes(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    let np = arrayLength(&probe_pos);
    if (p >= np) { return; }
    let pp = probe_pos[p].xyz;
    let n = arrayLength(&patches);
    var c0 = vec3<f32>(0.0); var c1 = vec3<f32>(0.0);
    var c2 = vec3<f32>(0.0); var c3 = vec3<f32>(0.0);
    var c4 = vec3<f32>(0.0); var c5 = vec3<f32>(0.0);
    for (var j: u32 = 0u; j < n; j = j + 1u) {
        let pj = patches[j];
        let d = pj.pos_area.xyz - pp;
        let r2 = dot(d, d) + 0.25;
        let inv_r = inverseSqrt(r2);
        let u = d * inv_r;
        let cj = max(0.0, -dot(u, pj.nrm_pad.xyz));
        let area_j = pj.pos_area.w;
        let w = (cj * area_j) / (3.14159265 * r2 + area_j);
        let rad = total_rad[j].xyz * w;
        c0 += rad * max(0.0, u.x);  c1 += rad * max(0.0, -u.x);
        c2 += rad * max(0.0, u.y);  c3 += rad * max(0.0, -u.y);
        c4 += rad * max(0.0, u.z);  c5 += rad * max(0.0, -u.z);
    }
    let base = p * 6u;
    out_cubes[base + 0u] = vec4<f32>(c0, 0.0);
    out_cubes[base + 1u] = vec4<f32>(c1, 0.0);
    out_cubes[base + 2u] = vec4<f32>(c2, 0.0);
    out_cubes[base + 3u] = vec4<f32>(c3, 0.0);
    out_cubes[base + 4u] = vec4<f32>(c4, 0.0);
    out_cubes[base + 5u] = vec4<f32>(c5, 0.0);
}
"#;

// Cleanroom AFTERLIGHT Piscine des Ormes GPU Ray + GGX PBR + Volumetric God-Ray + ACES + Quartic Bodycam Shader!
// Supports y_start / y_count row-slice rendering for true Heterogeneous Dual-GPU Split-Frame 4K Execution!
const WGSL_AFTERLIGHT_RENDER: &str = r#"
struct RenderUniforms {
    width: u32,
    height: u32,
    y_start: u32,
    y_count: u32,
    vol_steps: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}
@group(0) @binding(0) var<uniform> u: RenderUniforms;
@group(0) @binding(1) var<storage, read_write> fb_rgba: array<u32>;

// Deterministic integer bit-mix hash (100% cross-vendor bit-exact across NVIDIA Ada & AMD RDNA 3.5!
// Fixes the 43.9% pixel divergence caused by fract(sin()) ULP differences between PTX and LLPC!)
fn hash2(p: vec2<f32>) -> f32 {
    let xi = bitcast<u32>(i32(p.x));
    let yi = bitcast<u32>(i32(p.y));
    var n = (xi * 374761393u) ^ (yi * 668265263u);
    n = (n ^ (n >> 13u)) * 1274126177u;
    n = n ^ (n >> 16u);
    return f32(n & 16777215u) / 16777215.0;
}

fn vnoise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let sm = f * f * (3.0 - 2.0 * f);
    let a = hash2(i);
    let b = hash2(i + vec2<f32>(1.0, 0.0));
    let c = hash2(i + vec2<f32>(0.0, 1.0));
    let d = hash2(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, sm.x), mix(c, d, sm.x), sm.y);
}

fn fbm(p_in: vec2<f32>) -> f32 {
    var p = p_in;
    var acc = 0.0;
    var amp = 0.52;
    for (var i = 0; i < 4; i = i + 1) {
        acc += amp * vnoise(p);
        p = p * 2.07 + vec2<f32>(13.7, 7.1);
        amp *= 0.5;
    }
    return acc;
}

fn hit_box(ro: vec3<f32>, invd: vec3<f32>, mn: vec3<f32>, mx: vec3<f32>, best_t: f32) -> vec4<f32> {
    let t1 = (mn - ro) * invd;
    let t2 = (mx - ro) * invd;
    let tmin = min(t1, t2);
    let tmax = max(t1, t2);
    let tn = max(max(tmin.x, tmin.y), tmin.z);
    let tf = min(min(tmax.x, tmax.y), tmax.z);
    if (tf >= max(tn, 0.002) && tn < best_t && tn > 0.002) {
        var n = vec3<f32>(0.0, 1.0, 0.0);
        if (abs(tn - tmin.x) < 1e-4) { n = vec3<f32>(-sign(invd.x), 0.0, 0.0); }
        else if (abs(tn - tmin.y) < 1e-4) { n = vec3<f32>(0.0, -sign(invd.y), 0.0); }
        else { n = vec3<f32>(0.0, 0.0, -sign(invd.z)); }
        return vec4<f32>(n, tn);
    }
    return vec4<f32>(0.0, 0.0, 0.0, -1.0);
}

fn window_trans(p: vec3<f32>, sun_dir: vec3<f32>) -> f32 {
    if (sun_dir.x >= -1e-4) { return 0.0; }
    let t = (-11.35 - p.x) / sun_dir.x;
    if (t <= 0.0) { return 0.0; }
    let wy = p.y + sun_dir.y * t;
    let wz = p.z + sun_dir.z * t;
    if (wy < 1.15 || wy > 6.10 || wz < -12.8 || wz > 13.5) { return 0.0; }
    let local_z = fract((wz + 12.9) / 3.8) * 3.8 - 1.9;
    if (abs(local_z) > 1.38) { return 0.0; }
    if (wy <= 4.70) {
        let gz = fract((local_z + 1.38) / 0.552);
        let gy = fract((wy - 1.15) / 0.592);
        if (gz < 0.075 || gz > 0.925 || gy < 0.075 || gy > 0.925) { return 0.0; }
        return 1.0;
    }
    let dy = wy - 4.70;
    let r = sqrt(local_z * local_z + dy * dy);
    if (r > 1.38) { return 0.0; }
    let spoke = fract((atan2(dy, local_z) / 3.14159265) * 6.0);
    if (r > 1.29 || (r > 0.48 && r < 0.55) || spoke < 0.07 || spoke > 0.93) { return 0.0; }
    return 1.0;
}

fn aces_filmic(x_in: vec3<f32>) -> vec3<f32> {
    let x = max(vec3<f32>(0.0), x_in - vec3<f32>(0.0022));
    let y = clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
    return sqrt(y);
}

@compute @workgroup_size(16, 16)
fn render_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let ly = gid.y;
    if (px >= u.width || ly >= u.y_count) { return; }
    let py = u.y_start + ly;
    if (py >= u.height) { return; }

    let w_f = f32(u.width);
    let h_f = f32(u.height);
    let aspect = w_f / h_f;
    let nx_ndc = (f32(px) + 0.5) / w_f * 2.0 - 1.0;
    let ny_ndc = 1.0 - (f32(py) + 0.5) / h_f * 2.0;

    // Exact Afterlight quartic bodycam radial warp + rounded bezel mask
    let r2 = nx_ndc * nx_ndc + ny_ndc * ny_ndc;
    let bend = (1.0 + 0.103 * (r2 + 0.31 * r2 * r2 - 0.968)) * 0.88;
    let wx = nx_ndc * bend;
    let wy = ny_ndc * bend;

    let corner_r = 0.158 * min(1.0, aspect);
    let bd = max(abs(vec2<f32>(nx_ndc, ny_ndc)) - vec2<f32>(1.0 - corner_r), vec2<f32>(0.0));
    let sd = length(bd) - corner_r;
    let bezel = clamp((0.014 - sd) / 0.022, 0.0, 1.0);
    let vig = clamp(1.0 - 0.24 * r2, 0.35, 1.0) * bezel;

    let ro = vec3<f32>(-7.4, 1.82, -14.9);
    let yaw = radians(22.0);
    let pitch = radians(-7.5);
    let fwd = normalize(vec3<f32>(sin(yaw) * cos(pitch), sin(pitch), cos(yaw) * cos(pitch)));
    let right = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), fwd));
    let up = cross(fwd, right);
    let tan_h = tan(radians(35.5));
    let rd = normalize(fwd + right * (wx * aspect * tan_h) + up * (wy * tan_h));
    let invd = 1.0 / select(rd, vec3<f32>(1e-6), abs(rd) < vec3<f32>(1e-6));

    let sun_dir = normalize(vec3<f32>(-0.800, 0.423, 0.425));
    let sun_col = vec3<f32>(6.2, 5.15, 3.47);

    var bt: f32 = 44.0;
    var hn = vec3<f32>(0.0, 1.0, 0.0);
    var mat_id: u32 = 0u; // 0=sky, 1=deck, 2=pool_floor, 3=pool_tile, 4=wall, 5=vault, 6=pillar

    // Trace architectural Piscine des Ormes hall boxes
    var h = hit_box(ro, invd, vec3<f32>(-11.8, -0.5, -16.8), vec3<f32>(-6.2, 0.0, 16.8), bt);
    if (h.w > 0.0) { bt = h.w; hn = h.xyz; mat_id = 1u; }
    h = hit_box(ro, invd, vec3<f32>(4.8, -0.5, -16.8), vec3<f32>(15.0, 0.0, 16.8), bt);
    if (h.w > 0.0) { bt = h.w; hn = h.xyz; mat_id = 1u; }
    h = hit_box(ro, invd, vec3<f32>(-6.2, -0.5, -16.8), vec3<f32>(4.8, 0.0, -11.5), bt);
    if (h.w > 0.0) { bt = h.w; hn = h.xyz; mat_id = 1u; }
    h = hit_box(ro, invd, vec3<f32>(-6.2, -2.55, -11.5), vec3<f32>(4.8, -2.15, 13.5), bt);
    if (h.w > 0.0) { bt = h.w; hn = h.xyz; mat_id = 2u; }
    h = hit_box(ro, invd, vec3<f32>(-6.5, -2.35, -11.5), vec3<f32>(-6.2, 0.0, 13.5), bt);
    if (h.w > 0.0) { bt = h.w; hn = h.xyz; mat_id = 3u; }
    h = hit_box(ro, invd, vec3<f32>(4.8, -2.35, -11.5), vec3<f32>(5.1, 0.0, 13.5), bt);
    if (h.w > 0.0) { bt = h.w; hn = h.xyz; mat_id = 3u; }
    h = hit_box(ro, invd, vec3<f32>(-6.2, -2.35, 13.5), vec3<f32>(4.8, 0.0, 13.8), bt);
    if (h.w > 0.0) { bt = h.w; hn = h.xyz; mat_id = 3u; }
    h = hit_box(ro, invd, vec3<f32>(-12.0, 0.0, 16.5), vec3<f32>(15.0, 12.2, 17.1), bt);
    if (h.w > 0.0) { bt = h.w; hn = h.xyz; mat_id = 4u; }
    h = hit_box(ro, invd, vec3<f32>(9.0, 0.0, -16.8), vec3<f32>(9.4, 4.7, 16.8), bt);
    if (h.w > 0.0) { bt = h.w; hn = h.xyz; mat_id = 4u; }
    h = hit_box(ro, invd, vec3<f32>(6.7, 4.7, -16.8), vec3<f32>(14.6, 5.2, 16.8), bt);
    if (h.w > 0.0) { bt = h.w; hn = h.xyz; mat_id = 4u; }
    h = hit_box(ro, invd, vec3<f32>(-12.0, 0.0, -16.8), vec3<f32>(-11.35, 1.15, 16.8), bt);
    if (h.w > 0.0) { bt = h.w; hn = h.xyz; mat_id = 4u; }
    h = hit_box(ro, invd, vec3<f32>(-12.0, 6.08, -16.8), vec3<f32>(-11.30, 9.6, 16.8), bt);
    if (h.w > 0.0) { bt = h.w; hn = h.xyz; mat_id = 4u; }
    // 6 Colonnade Pillars
    for (var ci = 0; ci < 6; ci = ci + 1) {
        let cz = -10.5 + f32(ci) * 4.7;
        h = hit_box(ro, invd, vec3<f32>(7.0, 0.0, cz - 0.38), vec3<f32>(7.8, 4.7, cz + 0.38), bt);
        if (h.w > 0.0) { bt = h.w; hn = h.xyz; mat_id = 6u; }
    }
    // Left window wall piers
    for (var wi = 0; wi < 8; wi = wi + 1) {
        let pz = -14.8 + f32(wi) * 3.8;
        h = hit_box(ro, invd, vec3<f32>(-12.0, 1.15, pz + 1.38), vec3<f32>(-11.30, 6.08, pz + 2.42), bt);
        if (h.w > 0.0) { bt = h.w; hn = h.xyz; mat_id = 4u; }
    }
    // Barrel Vault Ceiling (analytic cylinder arc)
    if (rd.y > 0.0) {
        let ox = ro.x - 1.5;
        let oy = ro.y + 26.81;
        let a = rd.x * rd.x + rd.y * rd.y;
        let b = 2.0 * (ox * rd.x + oy * rd.y);
        let c = ox * ox + oy * oy - 36.41 * 36.41;
        let disc = b * b - 4.0 * a * c;
        if (disc >= 0.0) {
            let tv = (-b + sqrt(disc)) / (2.0 * a);
            if (tv > 0.02 && tv < bt) {
                let hp = ro + rd * tv;
                if (hp.y >= 6.8 && hp.z > -16.9 && hp.z < 16.9 && hp.x > -11.6 && hp.x < 14.8) {
                    bt = tv;
                    hn = normalize(vec3<f32>(1.5 - hp.x, -26.81 - hp.y, 0.0));
                    mat_id = 5u;
                }
            }
        }
    }

    var col = vec3<f32>(0.0);
    if (mat_id == 0u) {
        let up_f = clamp(rd.y, 0.0, 1.0);
        let sdot = max(0.0, dot(rd, sun_dir));
        col = mix(vec3<f32>(1.2, 0.98, 0.72), vec3<f32>(0.65, 1.08, 1.65), pow(up_f, 0.55));
        col += vec3<f32>(1.0, 0.83, 0.56) * (pow(sdot, 14.0) * 2.6 + pow(sdot, 120.0) * 12.0);
    } else {
        let hp = ro + rd * bt;
        let uv = select(select(hp.xy, hp.zy, abs(hn.x) > 0.6), hp.xz, abs(hn.y) > 0.6);
        let gr = fbm(uv * 0.75);
        let fine = vnoise(uv * 16.0);
        var alb = vec3<f32>(0.54, 0.49, 0.41) * (0.65 + 0.55 * gr) * (0.90 + 0.20 * fine);
        if (mat_id == 3u || mat_id == 2u) {
            let ts = select(4.0, 2.8, mat_id == 2u);
            let fuv = fract(uv * ts);
            let grout = select(0.0, 1.0, fuv.x < 0.06 || fuv.y < 0.06);
            alb = mix(vec3<f32>(0.22, 0.48, 0.46) * (0.72 + 0.45 * gr), vec3<f32>(0.05, 0.06, 0.06), grout * 0.8);
            if (mat_id == 2u) { alb = mix(alb, vec3<f32>(0.38, 0.35, 0.28) * (0.55 + 0.6 * gr), 0.52); }
        } else if (mat_id == 5u) {
            let tr = fract((hp.z + 15.0) / 3.8);
            let is_rib = tr < 0.08 || tr > 0.92 || fract((hp.x + 12.0) / 2.8) < 0.05;
            alb = select(vec3<f32>(0.34, 0.30, 0.25) * (0.6 + 0.6 * gr), vec3<f32>(0.11, 0.09, 0.08), is_rib);
        }
        let ndl = max(0.0, dot(hn, sun_dir));
        let wt = window_trans(hp + hn * 0.02, sun_dir);
        let direct = sun_col * alb * (ndl * wt * 0.92);
        // Warm 5-bounce ambient approximation + crevice AO
        let ao = clamp(1.0 - exp(-min(abs(hp.y), abs(hp.y + 2.15)) * 2.0) * 0.42, 0.45, 1.0);
        let bounce = vec3<f32>(0.42, 0.34, 0.25) * (0.45 + 0.55 * clamp(0.5 - hp.x * 0.04, 0.0, 1.0));
        col = direct + alb * bounce * ao;
        let fog = clamp(1.0 - exp(-bt * 0.008), 0.0, 0.22);
        col = mix(col, vec3<f32>(0.15, 0.11, 0.08), fog);
    }

    // Raymarched Volumetric God Rays!
    let steps = u.vol_steps;
    let march = min(bt, 24.0);
    let dt = march / f32(steps);
    let jit = fract(52.9829189 * fract(0.06711056 * f32(px) + 0.00583715 * f32(py)));
    let cos_t = dot(rd, sun_dir);
    let g = 0.64;
    let phase = clamp(0.35 + 2.15 * ((1.0 - g * g) / (12.56637 * pow(1.0 + g * g - 2.0 * g * cos_t, 1.5))), 0.3, 4.6);
    var vol = vec3<f32>(0.0);
    for (var s: u32 = 0u; s < steps; s = s + 1u) {
        let t = (f32(s) + jit) * dt;
        let q = ro + rd * t;
        if (q.x > -11.4 && q.x < 8.6 && q.y > -2.0 && q.y < 9.5) {
            let wt = window_trans(q, sun_dir);
            if (wt > 0.05) {
                vol += vec3<f32>(1.0, 0.83, 0.56) * (wt * dt * 0.015 * phase);
            }
        }
    }
    col += vol;

    // Shadow-toe blue tint + Narkowicz ACES + bodycam vignette/bezel
    let lum = dot(col, vec3<f32>(0.2126, 0.7152, 0.0722));
    let toe = max(0.0, 1.0 - lum * 4.5);
    col += vec3<f32>(-0.011, 0.004, 0.021) * toe;
    let out_rgb = clamp(aces_filmic(col * 0.92) * vig, vec3<f32>(0.0), vec3<f32>(1.0));
    let r8 = u32(out_rgb.x * 255.0);
    let g8 = u32(out_rgb.y * 255.0);
    let b8 = u32(out_rgb.z * 255.0);
    fb_rgba[ly * u.width + px] = r8 | (g8 << 8u) | (b8 << 16u) | (255u << 24u);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GemmParams {
    n: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PatchGpu {
    pos_area: [f32; 4],
    nrm_pad: [f32; 4],
    alb_pad: [f32; 4],
    dir_pad: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RenderUniforms {
    width: u32,
    height: u32,
    y_start: u32,
    y_count: u32,
    vol_steps: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[derive(Debug, Clone, Serialize)]
struct TransferPoint {
    size_mb: f64,
    upload_ms: f64,
    upload_gbps: f64,
    readback_ms: f64,
    readback_gbps: f64,
}

#[derive(Debug, Clone, Serialize)]
struct GpuSuiteResult {
    adapter_name: String,
    device_type: String,
    backend: String,
    vendor_id: u32,
    device_id: u32,
    driver_info: String,
    transfer_curve: Vec<TransferPoint>,
    device_copy_bw_gbs: f64,
    device_copy_ms: f64,
    fp32_fma_tflops: f64,
    fp32_fma_ms: f64,
    sgemm_1024_ms: f64,
    sgemm_1024_tflops: f64,
    sgemm_max_err: f64,
    gi_radiosity_5b_compute_ms: f64,
    gi_probes_compute_ms: f64,
    gi_total_compute_ms: f64,
    gi_total_e2e_with_readback_ms: f64,
    render_720p_ms: f64,
    render_720p_fps: f64,
    render_1080p_ms: f64,
    render_1080p_fps: f64,
    render_4k_ms: f64,
    render_4k_fps: f64,
    render_1080p_with_readback_ms: f64,
    render_1080p_checksum: u64,
}

#[derive(Debug, Clone, Serialize)]
struct SplitRatioResult {
    ratio_4090: f64,
    ratio_8060s: f64,
    gpu_4090_slice_ms: f64,
    gpu_8060s_slice_ms: f64,
    combined_wall_ms: f64,
    combined_fps: f64,
    speedup_vs_4090_solo: f64,
}

#[derive(Debug, Clone, Serialize)]
struct DualGpuReport {
    rtx4090: GpuSuiteResult,
    radeon8060s: GpuSuiteResult,
    dual_4k_split_sweep: Vec<SplitRatioResult>,
    best_split_ratio_4090: f64,
    best_dual_4k_fps: f64,
    best_dual_4k_speedup_vs_4090: f64,
    heavy_4k_4090_solo_ms: f64,
    heavy_4k_8060s_solo_ms: f64,
    heavy_4k_dual_best_ms: f64,
    heavy_4k_dual_best_ratio_4090: f64,
    heavy_4k_dual_speedup_vs_4090: f64,
    asymmetric_4090_4k_plus_8060s_gi_wall_ms: f64,
    asymmetric_4090_4k_ms: f64,
    asymmetric_8060s_gi_ms: f64,
    asymmetric_overlap_efficiency_pct: f64,
    pixel_parity_diff_pct: f64,
}

fn save_rgba_u32_png(path: &PathBuf, w: u32, h: u32, pixels: &[u32]) {
    let mut bytes = Vec::with_capacity((w * h * 4) as usize);
    for &p in pixels {
        bytes.push((p & 0xFF) as u8);
        bytes.push(((p >> 8) & 0xFF) as u8);
        bytes.push(((p >> 16) & 0xFF) as u8);
        bytes.push(((p >> 24) & 0xFF) as u8);
    }
    let f = File::create(path).expect("create png");
    let mut enc = png::Encoder::new(BufWriter::new(f), w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut wr = enc.write_header().expect("png header");
    wr.write_image_data(&bytes).expect("png write");
}

fn make_afterlight_patches(n: usize) -> (Vec<PatchGpu>, Vec<[f32; 4]>, Vec<[f32; 4]>) {
    let mut patches = Vec::with_capacity(n);
    let mut dir_init = Vec::with_capacity(n);
    for i in 0..n {
        let f = i as f32;
        let px = (f * 0.37).sin() * 11.0;
        let py = ((f * 0.19).cos() * 0.5 + 0.5) * 8.0;
        let pz = (f * 0.29).sin() * 16.0;
        let nx = (f * 0.53).sin();
        let ny = (f * 0.71).cos();
        let nz = (f * 0.13).sin();
        let l = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-6);
        let area = 0.8 + (f % 5.0) * 0.3;
        let d = if i % 3 == 0 { [3.2, 2.5, 1.6, 0.0] } else { [0.15, 0.18, 0.24, 0.0] };
        patches.push(PatchGpu {
            pos_area: [px, py, pz, area],
            nrm_pad: [nx / l, ny / l, nz / l, 0.0],
            alb_pad: [0.52, 0.46, 0.38, 0.0],
            dir_pad: d,
        });
        dir_init.push(d);
    }
    let np = 1152usize;
    let mut ppos = Vec::with_capacity(np);
    for i in 0..np {
        let f = i as f32;
        ppos.push([
            (f * 0.23).sin() * 10.5,
            0.5 + ((f * 0.17).cos() * 0.5 + 0.5) * 7.5,
            (f * 0.31).cos() * 15.0,
            0.0,
        ]);
    }
    (patches, dir_init, ppos)
}

fn create_device(adapter: &wgpu::Adapter) -> (wgpu::Device, wgpu::Queue) {
    let limits = wgpu::Limits {
        max_storage_buffer_binding_size: 256 * 1024 * 1024,
        max_buffer_size: 256 * 1024 * 1024,
        ..Default::default()
    };
    pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("safe-dual-probe"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
            memory_hints: wgpu::MemoryHints::Performance,
        },
        None,
    ))
    .expect("request_device")
}

fn bench_adapter(
    adapter: &wgpu::Adapter,
    out_png: &PathBuf,
) -> (GpuSuiteResult, Vec<u32>) {
    let info = adapter.get_info();
    let (device, queue) = create_device(adapter);

    // ── EXP 1: Host <-> GPU Transfer Bandwidth Curve (64 KB .. 128 MB) ──
    let mut transfer_curve = Vec::new();
    for &mb in &[0.0625_f64, 1.0, 16.0, 64.0, 128.0] {
        let n_bytes = (mb * 1024.0 * 1024.0) as usize;
        let host_data: Vec<u8> = (0..n_bytes).map(|i| (i & 0xFF) as u8).collect();
        let gpu_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("xfer_dev"),
            size: n_bytes as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let read_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("xfer_read"),
            size: n_bytes as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        // Warmup upload + readback
        queue.write_buffer(&gpu_buf, 0, &host_data);
        queue.submit([]);
        device.poll(wgpu::Maintain::Wait);

        let iters = if mb >= 64.0 { 4 } else { 8 };
        let mut best_up = f64::INFINITY;
        for _ in 0..iters {
            let t0 = Instant::now();
            queue.write_buffer(&gpu_buf, 0, &host_data);
            queue.submit([]);
            device.poll(wgpu::Maintain::Wait);
            best_up = best_up.min(t0.elapsed().as_secs_f64() * 1000.0);
        }

        let mut best_rd = f64::INFINITY;
        for _ in 0..iters {
            let t0 = Instant::now();
            let mut enc = device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(&gpu_buf, 0, &read_buf, 0, n_bytes as u64);
            queue.submit([enc.finish()]);
            let slice = read_buf.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
            device.poll(wgpu::Maintain::Wait);
            rx.recv().unwrap().unwrap();
            {
                let view = slice.get_mapped_range();
                std::hint::black_box(view[0]);
            }
            read_buf.unmap();
            best_rd = best_rd.min(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let gb = (n_bytes as f64) / 1e9;
        transfer_curve.push(TransferPoint {
            size_mb: mb,
            upload_ms: best_up,
            upload_gbps: gb / (best_up / 1000.0),
            readback_ms: best_rd,
            readback_gbps: gb / (best_rd / 1000.0),
        });
    }
    std::thread::sleep(Duration::from_millis(60));

    // ── EXP 2: Device-Local Memory Streaming Bandwidth (64 MiB read + 64 MiB write = 128 MiB/pass x 12) ──
    let n_vec4 = (64 * 1024 * 1024) / 16; // 4,194,304 vec4<f32> = 64 MiB
    let buf_sz = (n_vec4 * 16) as u64;
    let src_bw = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bw_src"),
        size: buf_sz,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let dst_bw = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bw_dst"),
        size: buf_sz,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let sh_bw = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("bw_copy"),
        source: wgpu::ShaderSource::Wgsl(WGSL_BW_COPY.into()),
    });
    let pipe_bw = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("pipe_bw"),
        layout: None,
        module: &sh_bw,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bg_bw = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bg_bw"),
        layout: &pipe_bw.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: src_bw.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: dst_bw.as_entire_binding() },
        ],
    });
    let wg_bw = (n_vec4 as u32) / 256;
    // Warmup
    {
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(&pipe_bw);
            cp.set_bind_group(0, &bg_bw, &[]);
            cp.dispatch_workgroups(wg_bw, 1, 1);
        }
        queue.submit([enc.finish()]);
        device.poll(wgpu::Maintain::Wait);
    }
    let bw_repeats = 12usize;
    let mut best_bw_ms = f64::INFINITY;
    for _ in 0..4 {
        let t0 = Instant::now();
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(&pipe_bw);
            cp.set_bind_group(0, &bg_bw, &[]);
            for _ in 0..bw_repeats {
                cp.dispatch_workgroups(wg_bw, 1, 1);
            }
        }
        queue.submit([enc.finish()]);
        device.poll(wgpu::Maintain::Wait);
        best_bw_ms = best_bw_ms.min((t0.elapsed().as_secs_f64() * 1000.0) / bw_repeats as f64);
    }
    let device_copy_bw_gbs = (2.0 * buf_sz as f64 / 1e9) / (best_bw_ms / 1000.0);
    drop((src_bw, dst_bw, bg_bw, pipe_bw));
    std::thread::sleep(Duration::from_millis(60));

    // ── EXP 3A: FP32 FMA Compute Roofline (TFLOPS) ──
    let n_fma: u32 = 2_097_152; // 2M threads x 64 iter x 8 vec4-FMA x 8 FLOP = 8.59 GFLOPs/dispatch
    let out_fma = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fma_out"),
        size: (n_fma as u64) * 16,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let sh_fma = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("sh_fma"),
        source: wgpu::ShaderSource::Wgsl(WGSL_FP32_ROOFLINE.into()),
    });
    let pipe_fma = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("pipe_fma"),
        layout: None,
        module: &sh_fma,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bg_fma = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bg_fma"),
        layout: &pipe_fma.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: out_fma.as_entire_binding() }],
    });
    // Warmup
    {
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(&pipe_fma);
            cp.set_bind_group(0, &bg_fma, &[]);
            cp.dispatch_workgroups(n_fma / 256, 1, 1);
        }
        queue.submit([enc.finish()]);
        device.poll(wgpu::Maintain::Wait);
    }
    let fma_repeats = 16usize;
    let mut best_fma_ms = f64::INFINITY;
    for _ in 0..4 {
        let t0 = Instant::now();
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(&pipe_fma);
            cp.set_bind_group(0, &bg_fma, &[]);
            for _ in 0..fma_repeats {
                cp.dispatch_workgroups(n_fma / 256, 1, 1);
            }
        }
        queue.submit([enc.finish()]);
        device.poll(wgpu::Maintain::Wait);
        best_fma_ms = best_fma_ms.min((t0.elapsed().as_secs_f64() * 1000.0) / fma_repeats as f64);
    }
    // 64 loops * 8 FMA/loop * 4 lanes * 2 FLOPs = 4096 FLOPs/thread
    let flops_per_dispatch = (n_fma as f64) * 4096.0;
    let fp32_fma_tflops = (flops_per_dispatch / 1e12) / (best_fma_ms / 1000.0);
    drop((out_fma, bg_fma, pipe_fma));
    std::thread::sleep(Duration::from_millis(60));

    // ── EXP 3B: Tiled 1024x1024 FP32 SGEMM + Numerical Verification ──
    let mn: usize = 1024;
    let mat_a_host: Vec<f32> = (0..mn * mn).map(|i| ((i % 31) as f32 - 15.0) * 0.02).collect();
    let mat_b_host: Vec<f32> = (0..mn * mn).map(|i| ((i % 29) as f32 - 14.0) * 0.02).collect();
    let p_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gp"),
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&p_buf, 0, bytemuck::bytes_of(&GemmParams { n: mn as u32, _p0: 0, _p1: 0, _p2: 0 }));
    let buf_a = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ga"),
        size: (mn * mn * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let buf_b = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gb"),
        size: (mn * mn * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let buf_c = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gc"),
        size: (mn * mn * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let buf_c_rd = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gc_rd"),
        size: (mn * 4) as u64, // Verify first row (1024 exact values)
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buf_a, 0, bytemuck::cast_slice(&mat_a_host));
    queue.write_buffer(&buf_b, 0, bytemuck::cast_slice(&mat_b_host));
    let sh_gemm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("sh_gemm"),
        source: wgpu::ShaderSource::Wgsl(WGSL_SGEMM.into()),
    });
    let pipe_gemm = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("pipe_gemm"),
        layout: None,
        module: &sh_gemm,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bg_gemm = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bg_gemm"),
        layout: &pipe_gemm.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: buf_a.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: buf_b.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: buf_c.as_entire_binding() },
        ],
    });
    // Warmup
    {
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(&pipe_gemm);
            cp.set_bind_group(0, &bg_gemm, &[]);
            cp.dispatch_workgroups((mn / 16) as u32, (mn / 16) as u32, 1);
        }
        enc.copy_buffer_to_buffer(&buf_c, 0, &buf_c_rd, 0, (mn * 4) as u64);
        queue.submit([enc.finish()]);
        device.poll(wgpu::Maintain::Wait);
    }
    // Check numerical accuracy on row 0
    let mut sgemm_max_err = 0.0_f64;
    {
        let slice = buf_c_rd.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();
        let view = slice.get_mapped_range();
        let row0: &[f32] = bytemuck::cast_slice(&view);
        for col in (0..mn).step_by(17) {
            let mut ref_v = 0.0_f64;
            for k in 0..mn {
                ref_v += (mat_a_host[k] as f64) * (mat_b_host[k * mn + col] as f64);
            }
            sgemm_max_err = sgemm_max_err.max((row0[col] as f64 - ref_v).abs());
        }
    }
    buf_c_rd.unmap();
    let gemm_reps = 12usize;
    let mut best_gemm_ms = f64::INFINITY;
    for _ in 0..4 {
        let t0 = Instant::now();
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(&pipe_gemm);
            cp.set_bind_group(0, &bg_gemm, &[]);
            for _ in 0..gemm_reps {
                cp.dispatch_workgroups((mn / 16) as u32, (mn / 16) as u32, 1);
            }
        }
        queue.submit([enc.finish()]);
        device.poll(wgpu::Maintain::Wait);
        best_gemm_ms = best_gemm_ms.min((t0.elapsed().as_secs_f64() * 1000.0) / gemm_reps as f64);
    }
    let sgemm_1024_tflops = (2.0 * (mn as f64).powi(3) / 1e12) / (best_gemm_ms / 1000.0);
    drop((p_buf, buf_a, buf_b, buf_c, buf_c_rd, bg_gemm, pipe_gemm));
    std::thread::sleep(Duration::from_millis(60));

    // ── EXP 4: Live AFTERLIGHT 5-Bounce Radiosity (N=512) + 1,152 6-Lobe Ambient Cubes! ──
    let (patches, dir_init, ppos) = make_afterlight_patches(512);
    let b_patches = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gi_p"),
        size: (patches.len() * std::mem::size_of::<PatchGpu>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let b_rad_a = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gi_ra"),
        size: (512 * 16) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let b_rad_b = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gi_rb"),
        size: (512 * 16) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let b_acc = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gi_acc"),
        size: (512 * 16) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let b_ppos = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gi_pp"),
        size: (ppos.len() * 16) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let cubes_bytes = (1152 * 6 * 16) as u64;
    let b_cubes = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gi_c"),
        size: cubes_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let b_cubes_rd = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gi_crd"),
        size: cubes_bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    queue.write_buffer(&b_patches, 0, bytemuck::cast_slice(&patches));
    queue.write_buffer(&b_rad_a, 0, bytemuck::cast_slice(&dir_init));
    queue.write_buffer(&b_acc, 0, bytemuck::cast_slice(&dir_init));
    queue.write_buffer(&b_ppos, 0, bytemuck::cast_slice(&ppos));

    let sh_rad = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("sh_rad"),
        source: wgpu::ShaderSource::Wgsl(WGSL_AFTERLIGHT_GI.into()),
    });
    let pipe_rad = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("pipe_rad"),
        layout: None,
        module: &sh_rad,
        entry_point: Some("radiosity_step"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bg_rad_ab = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bg_ab"),
        layout: &pipe_rad.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: b_patches.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: b_rad_a.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: b_rad_b.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: b_acc.as_entire_binding() },
        ],
    });
    let bg_rad_ba = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bg_ba"),
        layout: &pipe_rad.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: b_patches.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: b_rad_b.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: b_rad_a.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: b_acc.as_entire_binding() },
        ],
    });
    let sh_prb = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("sh_prb"),
        source: wgpu::ShaderSource::Wgsl(WGSL_AFTERLIGHT_PROBES.into()),
    });
    let pipe_prb = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("pipe_prb"),
        layout: None,
        module: &sh_prb,
        entry_point: Some("bake_probes"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bg_prb = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bg_prb"),
        layout: &pipe_prb.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: b_patches.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: b_acc.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: b_ppos.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: b_cubes.as_entire_binding() },
        ],
    });
    // Warmup
    {
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(&pipe_rad);
            for b in 0..5 {
                cp.set_bind_group(0, if b % 2 == 0 { &bg_rad_ab } else { &bg_rad_ba }, &[]);
                cp.dispatch_workgroups(512 / 64, 1, 1);
            }
            cp.set_pipeline(&pipe_prb);
            cp.set_bind_group(0, &bg_prb, &[]);
            cp.dispatch_workgroups(1152 / 64, 1, 1);
        }
        queue.submit([enc.finish()]);
        device.poll(wgpu::Maintain::Wait);
    }
    let gi_reps = 20usize;
    let mut best_rad_ms = f64::INFINITY;
    for _ in 0..5 {
        let t0 = Instant::now();
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(&pipe_rad);
            for _ in 0..gi_reps {
                for b in 0..5 {
                    cp.set_bind_group(0, if b % 2 == 0 { &bg_rad_ab } else { &bg_rad_ba }, &[]);
                    cp.dispatch_workgroups(512 / 64, 1, 1);
                }
            }
        }
        queue.submit([enc.finish()]);
        device.poll(wgpu::Maintain::Wait);
        best_rad_ms = best_rad_ms.min((t0.elapsed().as_secs_f64() * 1000.0) / gi_reps as f64);
    }
    let mut best_prb_ms = f64::INFINITY;
    for _ in 0..5 {
        let t0 = Instant::now();
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(&pipe_prb);
            cp.set_bind_group(0, &bg_prb, &[]);
            for _ in 0..gi_reps {
                cp.dispatch_workgroups(1152 / 64, 1, 1);
            }
        }
        queue.submit([enc.finish()]);
        device.poll(wgpu::Maintain::Wait);
        best_prb_ms = best_prb_ms.min((t0.elapsed().as_secs_f64() * 1000.0) / gi_reps as f64);
    }
    // End-to-end single live GI bake (upload patches + 5b radiosity + 1152 probes + CPU readback!)
    let mut best_gi_e2e = f64::INFINITY;
    for _ in 0..6 {
        let t0 = Instant::now();
        queue.write_buffer(&b_patches, 0, bytemuck::cast_slice(&patches));
        queue.write_buffer(&b_rad_a, 0, bytemuck::cast_slice(&dir_init));
        queue.write_buffer(&b_acc, 0, bytemuck::cast_slice(&dir_init));
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(&pipe_rad);
            for b in 0..5 {
                cp.set_bind_group(0, if b % 2 == 0 { &bg_rad_ab } else { &bg_rad_ba }, &[]);
                cp.dispatch_workgroups(512 / 64, 1, 1);
            }
            cp.set_pipeline(&pipe_prb);
            cp.set_bind_group(0, &bg_prb, &[]);
            cp.dispatch_workgroups(1152 / 64, 1, 1);
        }
        enc.copy_buffer_to_buffer(&b_cubes, 0, &b_cubes_rd, 0, cubes_bytes);
        queue.submit([enc.finish()]);
        let slice = b_cubes_rd.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();
        {
            let v = slice.get_mapped_range();
            std::hint::black_box(v[0]);
        }
        b_cubes_rd.unmap();
        best_gi_e2e = best_gi_e2e.min(t0.elapsed().as_secs_f64() * 1000.0);
    }
    drop((b_patches, b_rad_a, b_rad_b, b_acc, b_ppos, b_cubes, b_cubes_rd, bg_rad_ab, bg_rad_ba, bg_prb, pipe_rad, pipe_prb));
    std::thread::sleep(Duration::from_millis(60));

    // ── EXP 5: Real-Time AFTERLIGHT Ray + Volumetric + ACES + Bodycam Shader (720p, 1080p, 4K UHD!) ──
    let sh_ren = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("sh_ren"),
        source: wgpu::ShaderSource::Wgsl(WGSL_AFTERLIGHT_RENDER.into()),
    });
    let pipe_ren = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("pipe_ren"),
        layout: None,
        module: &sh_ren,
        entry_point: Some("render_main"),
        compilation_options: Default::default(),
        cache: None,
    });

    let bench_res = |w: u32, h: u32, vol_steps: u32, capture: bool| -> (f64, f64, Vec<u32>) {
        let fb_sz = (w * h * 4) as u64;
        let u_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ru"),
            size: std::mem::size_of::<RenderUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uni = RenderUniforms { width: w, height: h, y_start: 0, y_count: h, vol_steps, _p0: 0, _p1: 0, _p2: 0 };
        queue.write_buffer(&u_buf, 0, bytemuck::bytes_of(&uni));
        let fb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fb"),
            size: fb_sz,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_ren"),
            layout: &pipe_ren.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: fb.as_entire_binding() },
            ],
        });
        let gx = w.div_ceil(16);
        let gy = h.div_ceil(16);
        // Warmup
        {
            let mut enc = device.create_command_encoder(&Default::default());
            {
                let mut cp = enc.begin_compute_pass(&Default::default());
                cp.set_pipeline(&pipe_ren);
                cp.set_bind_group(0, &bg, &[]);
                cp.dispatch_workgroups(gx, gy, 1);
            }
            queue.submit([enc.finish()]);
            device.poll(wgpu::Maintain::Wait);
        }
        let reps = if w >= 3840 { 3 } else { 6 };
        let mut best_ms = f64::INFINITY;
        for _ in 0..4 {
            let t0 = Instant::now();
            let mut enc = device.create_command_encoder(&Default::default());
            {
                let mut cp = enc.begin_compute_pass(&Default::default());
                cp.set_pipeline(&pipe_ren);
                cp.set_bind_group(0, &bg, &[]);
                for _ in 0..reps {
                    cp.dispatch_workgroups(gx, gy, 1);
                }
            }
            queue.submit([enc.finish()]);
            device.poll(wgpu::Maintain::Wait);
            best_ms = best_ms.min((t0.elapsed().as_secs_f64() * 1000.0) / reps as f64);
        }
        let mut rb_ms = 0.0;
        let mut pixels = Vec::new();
        if capture {
            let rd = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("fb_rd"),
                size: fb_sz,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let t0 = Instant::now();
            let mut enc = device.create_command_encoder(&Default::default());
            {
                let mut cp = enc.begin_compute_pass(&Default::default());
                cp.set_pipeline(&pipe_ren);
                cp.set_bind_group(0, &bg, &[]);
                cp.dispatch_workgroups(gx, gy, 1);
            }
            enc.copy_buffer_to_buffer(&fb, 0, &rd, 0, fb_sz);
            queue.submit([enc.finish()]);
            let slice = rd.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
            device.poll(wgpu::Maintain::Wait);
            rx.recv().unwrap().unwrap();
            {
                let v = slice.get_mapped_range();
                pixels = bytemuck::cast_slice::<u8, u32>(&v).to_vec();
            }
            rd.unmap();
            rb_ms = t0.elapsed().as_secs_f64() * 1000.0;
        }
        (best_ms, rb_ms, pixels)
    };

    let (r720_ms, _, _) = bench_res(1280, 720, 32, false);
    let (r1080_ms, r1080_rb_ms, px_1080) = bench_res(1920, 1080, 32, true);
    let (r4k_ms, _, _) = bench_res(3840, 2160, 32, false);
    save_rgba_u32_png(out_png, 1920, 1080, &px_1080);

    let mut ck = 0xcbf29ce484222325_u64;
    for &p in px_1080.iter().step_by(13) {
        ck ^= p as u64;
        ck = ck.wrapping_mul(0x100000001b3);
    }

    (
        GpuSuiteResult {
            adapter_name: info.name,
            device_type: format!("{:?}", info.device_type),
            backend: format!("{:?}", info.backend),
            vendor_id: info.vendor,
            device_id: info.device,
            driver_info: info.driver_info,
            transfer_curve,
            device_copy_bw_gbs,
            device_copy_ms: best_bw_ms,
            fp32_fma_tflops,
            fp32_fma_ms: best_fma_ms,
            sgemm_1024_ms: best_gemm_ms,
            sgemm_1024_tflops,
            sgemm_max_err,
            gi_radiosity_5b_compute_ms: best_rad_ms,
            gi_probes_compute_ms: best_prb_ms,
            gi_total_compute_ms: best_rad_ms + best_prb_ms,
            gi_total_e2e_with_readback_ms: best_gi_e2e,
            render_720p_ms: r720_ms,
            render_720p_fps: 1000.0 / r720_ms.max(0.001),
            render_1080p_ms: r1080_ms,
            render_1080p_fps: 1000.0 / r1080_ms.max(0.001),
            render_4k_ms: r4k_ms,
            render_4k_fps: 1000.0 / r4k_ms.max(0.001),
            render_1080p_with_readback_ms: r1080_rb_ms,
            render_1080p_checksum: ck,
        },
        px_1080,
    )
}

fn run_dual_gpu_experiments(
    ad_4090: &wgpu::Adapter,
    ad_8060s: &wgpu::Adapter,
    solo_4090_4k_ms: f64,
) -> (Vec<SplitRatioResult>, f64, f64, f64, f64, f64, f64, f64, f64, f64) {
    let (dev_n, q_n) = create_device(ad_4090);
    let (dev_a, q_a) = create_device(ad_8060s);

    let make_ren = |dev: &wgpu::Device| {
        let sh = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("dual_ren"),
            source: wgpu::ShaderSource::Wgsl(WGSL_AFTERLIGHT_RENDER.into()),
        });
        dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("dual_pipe"),
            layout: None,
            module: &sh,
            entry_point: Some("render_main"),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    let pipe_n = make_ren(&dev_n);
    let pipe_a = make_ren(&dev_a);

    // EXP 6A: Heterogeneous Split-Frame 4K (3840x2160) Sweep across 4090 / 8060S ratios!
    let (w, h) = (3840u32, 2160u32);
    let fb_n = dev_n.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fb_n"),
        size: (w * h * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let fb_a = dev_a.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fb_a"),
        size: (w * h * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let u_n = dev_n.create_buffer(&wgpu::BufferDescriptor {
        label: Some("u_n"),
        size: std::mem::size_of::<RenderUniforms>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let u_a = dev_a.create_buffer(&wgpu::BufferDescriptor {
        label: Some("u_a"),
        size: std::mem::size_of::<RenderUniforms>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bg_n = dev_n.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bg_n"),
        layout: &pipe_n.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: u_n.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: fb_n.as_entire_binding() },
        ],
    });
    let bg_a = dev_a.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bg_a"),
        layout: &pipe_a.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: u_a.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: fb_a.as_entire_binding() },
        ],
    });

    let mut splits = Vec::new();
    for &r4090 in &[0.65_f64, 0.72, 0.78, 0.84, 0.90] {
        let rows_n = (((h as f64) * r4090).round() as u32 / 16) * 16;
        let rows_a = h - rows_n;
        let uni_n = RenderUniforms { width: w, height: h, y_start: 0, y_count: rows_n, vol_steps: 32, _p0: 0, _p1: 0, _p2: 0 };
        let uni_a = RenderUniforms { width: w, height: h, y_start: rows_n, y_count: rows_a, vol_steps: 32, _p0: 0, _p1: 0, _p2: 0 };
        q_n.write_buffer(&u_n, 0, bytemuck::bytes_of(&uni_n));
        q_a.write_buffer(&u_a, 0, bytemuck::bytes_of(&uni_a));

        let gx = w.div_ceil(16);
        let gy_n = rows_n.div_ceil(16);
        let gy_a = rows_a.div_ceil(16);

        let mut best_wall = f64::INFINITY;
        let mut best_n = 0.0;
        let mut best_a = 0.0;
        for _ in 0..4 {
            let t_wall = Instant::now();
            let (tn, ta) = std::thread::scope(|s| {
                let h1 = s.spawn(|| {
                    let t0 = Instant::now();
                    let mut enc = dev_n.create_command_encoder(&Default::default());
                    {
                        let mut cp = enc.begin_compute_pass(&Default::default());
                        cp.set_pipeline(&pipe_n);
                        cp.set_bind_group(0, &bg_n, &[]);
                        for _ in 0..3 { cp.dispatch_workgroups(gx, gy_n, 1); }
                    }
                    q_n.submit([enc.finish()]);
                    dev_n.poll(wgpu::Maintain::Wait);
                    t0.elapsed().as_secs_f64() * 1000.0 / 3.0
                });
                let h2 = s.spawn(|| {
                    let t0 = Instant::now();
                    let mut enc = dev_a.create_command_encoder(&Default::default());
                    {
                        let mut cp = enc.begin_compute_pass(&Default::default());
                        cp.set_pipeline(&pipe_a);
                        cp.set_bind_group(0, &bg_a, &[]);
                        for _ in 0..3 { cp.dispatch_workgroups(gx, gy_a, 1); }
                    }
                    q_a.submit([enc.finish()]);
                    dev_a.poll(wgpu::Maintain::Wait);
                    t0.elapsed().as_secs_f64() * 1000.0 / 3.0
                });
                (h1.join().unwrap(), h2.join().unwrap())
            });
            let wall = t_wall.elapsed().as_secs_f64() * 1000.0 / 3.0;
            if wall < best_wall {
                best_wall = wall;
                best_n = tn;
                best_a = ta;
            }
        }
        splits.push(SplitRatioResult {
            ratio_4090: r4090,
            ratio_8060s: 1.0 - r4090,
            gpu_4090_slice_ms: best_n,
            gpu_8060s_slice_ms: best_a,
            combined_wall_ms: best_wall,
            combined_fps: 1000.0 / best_wall.max(0.001),
            speedup_vs_4090_solo: solo_4090_4k_ms / best_wall.max(0.001),
        });
    }

    // EXP 6A-HEAVY: Heavy 4K Cinema Volumetric Workload (256 raymarch steps -> ~8-20ms on 4090, ~50-80ms on 8060S!)
    // Tests whether heterogeneous split-frame BEATS RTX 4090 solo once frame compute >> ~1.2ms sync overhead!
    let heavy_steps = 256u32;
    let uni_hn = RenderUniforms { width: w, height: h, y_start: 0, y_count: h, vol_steps: heavy_steps, _p0: 0, _p1: 0, _p2: 0 };
    q_n.write_buffer(&u_n, 0, bytemuck::bytes_of(&uni_hn));
    q_a.write_buffer(&u_a, 0, bytemuck::bytes_of(&uni_hn));
    let mut heavy_4090_solo_ms = f64::INFINITY;
    for _ in 0..3 {
        let t0 = Instant::now();
        let mut enc = dev_n.create_command_encoder(&Default::default());
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(&pipe_n);
            cp.set_bind_group(0, &bg_n, &[]);
            cp.dispatch_workgroups(w / 16, h / 16, 1);
        }
        q_n.submit([enc.finish()]);
        dev_n.poll(wgpu::Maintain::Wait);
        heavy_4090_solo_ms = heavy_4090_solo_ms.min(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let mut heavy_8060s_solo_ms = f64::INFINITY;
    for _ in 0..3 {
        let t0 = Instant::now();
        let mut enc = dev_a.create_command_encoder(&Default::default());
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(&pipe_a);
            cp.set_bind_group(0, &bg_a, &[]);
            cp.dispatch_workgroups(w / 16, h / 16, 1);
        }
        q_a.submit([enc.finish()]);
        dev_a.poll(wgpu::Maintain::Wait);
        heavy_8060s_solo_ms = heavy_8060s_solo_ms.min(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let mut heavy_dual_best_ms = f64::INFINITY;
    let mut heavy_dual_best_r = 0.85_f64;
    for &r4090 in &[0.78_f64, 0.84, 0.88, 0.91] {
        let rows_n = (((h as f64) * r4090).round() as u32 / 16) * 16;
        let rows_a = h - rows_n;
        let un = RenderUniforms { width: w, height: h, y_start: 0, y_count: rows_n, vol_steps: heavy_steps, _p0: 0, _p1: 0, _p2: 0 };
        let ua = RenderUniforms { width: w, height: h, y_start: rows_n, y_count: rows_a, vol_steps: heavy_steps, _p0: 0, _p1: 0, _p2: 0 };
        q_n.write_buffer(&u_n, 0, bytemuck::bytes_of(&un));
        q_a.write_buffer(&u_a, 0, bytemuck::bytes_of(&ua));
        let mut bw = f64::INFINITY;
        for _ in 0..3 {
            let tw = Instant::now();
            std::thread::scope(|s| {
                s.spawn(|| {
                    let mut enc = dev_n.create_command_encoder(&Default::default());
                    {
                        let mut cp = enc.begin_compute_pass(&Default::default());
                        cp.set_pipeline(&pipe_n);
                        cp.set_bind_group(0, &bg_n, &[]);
                        cp.dispatch_workgroups(w / 16, rows_n.div_ceil(16), 1);
                    }
                    q_n.submit([enc.finish()]);
                    dev_n.poll(wgpu::Maintain::Wait);
                });
                s.spawn(|| {
                    let mut enc = dev_a.create_command_encoder(&Default::default());
                    {
                        let mut cp = enc.begin_compute_pass(&Default::default());
                        cp.set_pipeline(&pipe_a);
                        cp.set_bind_group(0, &bg_a, &[]);
                        cp.dispatch_workgroups(w / 16, rows_a.div_ceil(16), 1);
                    }
                    q_a.submit([enc.finish()]);
                    dev_a.poll(wgpu::Maintain::Wait);
                });
            });
            bw = bw.min(tw.elapsed().as_secs_f64() * 1000.0);
        }
        if bw < heavy_dual_best_ms {
            heavy_dual_best_ms = bw;
            heavy_dual_best_r = r4090;
        }
    }
    let heavy_dual_sp = heavy_4090_solo_ms / heavy_dual_best_ms.max(0.001);

    // EXP 6B: Asymmetric Producer-Consumer Co-Execution:
    //   RTX 4090 renders full 4K frame WHILE Radeon 8060S simultaneously bakes 5-bounce GI + 1,152 6-lobe cubes in UMA!
    let uni_full = RenderUniforms { width: w, height: h, y_start: 0, y_count: h, vol_steps: 32, _p0: 0, _p1: 0, _p2: 0 };
    q_n.write_buffer(&u_n, 0, bytemuck::bytes_of(&uni_full));
    let (patches, dir_init, ppos) = make_afterlight_patches(512);
    let b_p = dev_a.create_buffer(&wgpu::BufferDescriptor { label: None, size: (patches.len() * std::mem::size_of::<PatchGpu>()) as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let b_ra = dev_a.create_buffer(&wgpu::BufferDescriptor { label: None, size: (512 * 16) as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let b_rb = dev_a.create_buffer(&wgpu::BufferDescriptor { label: None, size: (512 * 16) as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let b_ac = dev_a.create_buffer(&wgpu::BufferDescriptor { label: None, size: (512 * 16) as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let b_pp = dev_a.create_buffer(&wgpu::BufferDescriptor { label: None, size: (ppos.len() * 16) as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let b_cb = dev_a.create_buffer(&wgpu::BufferDescriptor { label: None, size: (1152 * 6 * 16) as u64, usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false });
    q_a.write_buffer(&b_p, 0, bytemuck::cast_slice(&patches));
    q_a.write_buffer(&b_ra, 0, bytemuck::cast_slice(&dir_init));
    q_a.write_buffer(&b_ac, 0, bytemuck::cast_slice(&dir_init));
    q_a.write_buffer(&b_pp, 0, bytemuck::cast_slice(&ppos));
    let sh_rad = dev_a.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(WGSL_AFTERLIGHT_GI.into()) });
    let pipe_rad = dev_a.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &sh_rad, entry_point: Some("radiosity_step"), compilation_options: Default::default(), cache: None });
    let bg_ab = dev_a.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe_rad.get_bind_group_layout(0), entries: &[
        wgpu::BindGroupEntry { binding: 0, resource: b_p.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 1, resource: b_ra.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 2, resource: b_rb.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 3, resource: b_ac.as_entire_binding() },
    ]});
    let bg_ba = dev_a.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe_rad.get_bind_group_layout(0), entries: &[
        wgpu::BindGroupEntry { binding: 0, resource: b_p.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 1, resource: b_rb.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 2, resource: b_ra.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 3, resource: b_ac.as_entire_binding() },
    ]});
    let sh_prb = dev_a.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(WGSL_AFTERLIGHT_PROBES.into()) });
    let pipe_prb = dev_a.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &sh_prb, entry_point: Some("bake_probes"), compilation_options: Default::default(), cache: None });
    let bg_prb = dev_a.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe_prb.get_bind_group_layout(0), entries: &[
        wgpu::BindGroupEntry { binding: 0, resource: b_p.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 1, resource: b_ac.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 2, resource: b_pp.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 3, resource: b_cb.as_entire_binding() },
    ]});

    let mut asym_wall = f64::INFINITY;
    let mut asym_n = 0.0;
    let mut asym_a = 0.0;
    for _ in 0..4 {
        let tw = Instant::now();
        let (tn, ta) = std::thread::scope(|s| {
            let h1 = s.spawn(|| {
                let t0 = Instant::now();
                let mut enc = dev_n.create_command_encoder(&Default::default());
                {
                    let mut cp = enc.begin_compute_pass(&Default::default());
                    cp.set_pipeline(&pipe_n);
                    cp.set_bind_group(0, &bg_n, &[]);
                    for _ in 0..4 { cp.dispatch_workgroups(w / 16, h / 16, 1); }
                }
                q_n.submit([enc.finish()]);
                dev_n.poll(wgpu::Maintain::Wait);
                t0.elapsed().as_secs_f64() * 1000.0 / 4.0
            });
            let h2 = s.spawn(|| {
                let t0 = Instant::now();
                let mut enc = dev_a.create_command_encoder(&Default::default());
                {
                    let mut cp = enc.begin_compute_pass(&Default::default());
                    for _ in 0..4 {
                        cp.set_pipeline(&pipe_rad);
                        for b in 0..5 {
                            cp.set_bind_group(0, if b % 2 == 0 { &bg_ab } else { &bg_ba }, &[]);
                            cp.dispatch_workgroups(512 / 64, 1, 1);
                        }
                        cp.set_pipeline(&pipe_prb);
                        cp.set_bind_group(0, &bg_prb, &[]);
                        cp.dispatch_workgroups(1152 / 64, 1, 1);
                    }
                }
                q_a.submit([enc.finish()]);
                dev_a.poll(wgpu::Maintain::Wait);
                t0.elapsed().as_secs_f64() * 1000.0 / 4.0
            });
            (h1.join().unwrap(), h2.join().unwrap())
        });
        let wms = tw.elapsed().as_secs_f64() * 1000.0 / 4.0;
        if wms < asym_wall {
            asym_wall = wms;
            asym_n = tn;
            asym_a = ta;
        }
    }
    let serial_ms = asym_n + asym_a;
    let overlap_eff = ((serial_ms - asym_wall) / asym_a.max(0.001) * 100.0).clamp(0.0, 100.0);
    (splits, heavy_4090_solo_ms, heavy_8060s_solo_ms, heavy_dual_best_ms, heavy_dual_best_r, heavy_dual_sp, asym_wall, asym_n, asym_a, overlap_eff)
}

fn main() {
    let out_dir = PathBuf::from(r"./local_out");
    std::fs::create_dir_all(&out_dir).expect("mkdir");

    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..Default::default()
    });
    let adapters = instance.enumerate_adapters(wgpu::Backends::VULKAN);
    println!("=== SAFE DUAL-GPU VULKAN 1.4 ADAPTER DISCOVERY ({} adapters) ===", adapters.len());
    for (idx, a) in adapters.iter().enumerate() {
        let i = a.get_info();
        println!("  [{}] {} | {:?} | {:?} | vendor=0x{:04x} device=0x{:04x} | {}",
            idx, i.name, i.device_type, i.backend, i.vendor, i.device, i.driver_info);
    }

    let ad_4090 = adapters.iter().find(|a| a.get_info().name.contains("4090")).expect("RTX 4090 not found");
    let ad_8060s = adapters.iter().find(|a| a.get_info().name.contains("8060S")).expect("Radeon 8060S not found");

    println!("\n[1/3] Running safe bounded probe on NVIDIA GeForce RTX 4090 (<=128 MiB, <150 ms/dispatch)...");
    let (res_4090, px_4090) = bench_adapter(ad_4090, &out_dir.join("gpu_afterlight_4090_1080p.png"));
    std::thread::sleep(Duration::from_millis(120));

    println!("[2/3] Running safe bounded probe on AMD Radeon 8060S UMA (<=128 MiB, <150 ms/dispatch)...");
    let (res_8060s, px_8060s) = bench_adapter(ad_8060s, &out_dir.join("gpu_afterlight_8060s_1080p.png"));
    std::thread::sleep(Duration::from_millis(120));

    // Pixel parity check between RTX 4090 and Radeon 8060S 1080p renders!
    let mut diff_px = 0usize;
    for (&a, &b) in px_4090.iter().zip(px_8060s.iter()) {
        let dr = ((a & 0xFF) as i32 - (b & 0xFF) as i32).abs();
        let dg = (((a >> 8) & 0xFF) as i32 - ((b >> 8) & 0xFF) as i32).abs();
        let db = (((a >> 16) & 0xFF) as i32 - ((b >> 16) & 0xFF) as i32).abs();
        if dr > 2 || dg > 2 || db > 2 { diff_px += 1; }
    }
    let pixel_parity_diff_pct = (diff_px as f64 / px_4090.len().max(1) as f64) * 100.0;

    println!("[3/3] Running heterogeneous concurrent dual-GPU split-4K (light + heavy 256-step) & asymmetric 4K+GI...");
    let (splits, h4090, h8060s, hdual, hratio, hsp, asym_wall, asym_n, asym_a, overlap_eff) =
        run_dual_gpu_experiments(ad_4090, ad_8060s, res_4090.render_4k_ms);
    let best_sp = splits.iter().max_by(|a, b| a.combined_fps.total_cmp(&b.combined_fps)).unwrap().clone();

    println!("\n=== SAFE EMPIRICAL SUMMARY: RTX 4090 (PCIe 4.0 x4) vs RADEON 8060S (72.35 GiB UMA) ===");
    println!("  Device-Local Mem BW:   4090 = {:6.1} GB/s | 8060S = {:6.1} GB/s ({:.2}x)",
        res_4090.device_copy_bw_gbs, res_8060s.device_copy_bw_gbs, res_4090.device_copy_bw_gbs / res_8060s.device_copy_bw_gbs);
    println!("  FP32 FMA Roofline:     4090 = {:6.2} TF   | 8060S = {:6.2} TF   ({:.2}x)",
        res_4090.fp32_fma_tflops, res_8060s.fp32_fma_tflops, res_4090.fp32_fma_tflops / res_8060s.fp32_fma_tflops);
    println!("  Tiled 1024^3 SGEMM:    4090 = {:6.2} TF ({:.2}ms, err={:.1e}) | 8060S = {:6.2} TF ({:.2}ms, err={:.1e})",
        res_4090.sgemm_1024_tflops, res_4090.sgemm_1024_ms, res_4090.sgemm_max_err,
        res_8060s.sgemm_1024_tflops, res_8060s.sgemm_1024_ms, res_8060s.sgemm_max_err);
    println!("  128 MB Upload/Read:    4090 = {:.2}/{:.2} GB/s (PCIe 4.0 x4!) | 8060S = {:.2}/{:.2} GB/s (UMA!)",
        res_4090.transfer_curve.last().unwrap().upload_gbps, res_4090.transfer_curve.last().unwrap().readback_gbps,
        res_8060s.transfer_curve.last().unwrap().upload_gbps, res_8060s.transfer_curve.last().unwrap().readback_gbps);
    println!("  Live 5B-GI + 1152 Prb: 4090 = {:.2} ms (E2E {:.2} ms) | 8060S = {:.2} ms (E2E {:.2} ms) [vs Zen5 F90 6.23 ms]",
        res_4090.gi_total_compute_ms, res_4090.gi_total_e2e_with_readback_ms,
        res_8060s.gi_total_compute_ms, res_8060s.gi_total_e2e_with_readback_ms);
    println!("  AFTERLIGHT 1080p RT:   4090 = {:6.1} FPS ({:.2}ms) | 8060S = {:6.1} FPS ({:.2}ms)",
        res_4090.render_1080p_fps, res_4090.render_1080p_ms, res_8060s.render_1080p_fps, res_8060s.render_1080p_ms);
    println!("  AFTERLIGHT 4K UHD RT:  4090 = {:6.1} FPS ({:.2}ms) | 8060S = {:6.1} FPS ({:.2}ms)",
        res_4090.render_4k_fps, res_4090.render_4k_ms, res_8060s.render_4k_fps, res_8060s.render_4k_ms);
    println!("  Dual-GPU Light 4K:     Best {:.0}/{:.0} split -> {:.1} FPS ({:.2}ms, {:.2}x vs 4090 solo)",
        best_sp.ratio_4090 * 100.0, best_sp.ratio_8060s * 100.0, best_sp.combined_fps, best_sp.combined_wall_ms, best_sp.speedup_vs_4090_solo);
    println!("  Dual-GPU Heavy 4K:     4090 solo={:.2}ms | 8060S solo={:.2}ms | Dual {:.0}/{:.0}={:.2}ms ({:.2}x vs 4090 solo!)",
        h4090, h8060s, hratio * 100.0, (1.0 - hratio) * 100.0, hdual, hsp);
    println!("  Asymmetric 4K + GI:    4090(4K)={:.2}ms + 8060S(GI)={:.2}ms concurrently in {:.2}ms ({:.1}% overlap hidden!)",
        asym_n, asym_a, asym_wall, overlap_eff);
    println!("  Cross-Vendor Parity:   1080p pixel diff (>2/255) = {:.4}% (integer hash fix!)", pixel_parity_diff_pct);

    let report = DualGpuReport {
        rtx4090: res_4090,
        radeon8060s: res_8060s,
        dual_4k_split_sweep: splits,
        best_split_ratio_4090: best_sp.ratio_4090,
        best_dual_4k_fps: best_sp.combined_fps,
        best_dual_4k_speedup_vs_4090: best_sp.speedup_vs_4090_solo,
        heavy_4k_4090_solo_ms: h4090,
        heavy_4k_8060s_solo_ms: h8060s,
        heavy_4k_dual_best_ms: hdual,
        heavy_4k_dual_best_ratio_4090: hratio,
        heavy_4k_dual_speedup_vs_4090: hsp,
        asymmetric_4090_4k_plus_8060s_gi_wall_ms: asym_wall,
        asymmetric_4090_4k_ms: asym_n,
        asymmetric_8060s_gi_ms: asym_a,
        asymmetric_overlap_efficiency_pct: overlap_eff,
        pixel_parity_diff_pct,
    };
    let out_json = out_dir.join("dual_gpu_probe_results.json");
    std::fs::write(&out_json, serde_json::to_string_pretty(&report).unwrap()).unwrap();
    println!("Saved JSON -> {}", out_json.display());
}
