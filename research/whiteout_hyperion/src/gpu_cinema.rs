//! WHITEOUT-HYPERION v1.1 — Native wgpu (DX12 / Vulkan) 4K Arctic Cinema & 5-Pass AI Motion-Guide Raytracer
//! STRICTLY PINNED TO AMD RADEON 8060S (0% RTX 4090 CONTENTION!) with WDDM TDR-Safe Tiled Dispatch!
//! v1.1 SOTA Geometry & Volumetric Upgrades:
//!   - Exact analytical Tapered Round-Cone ray intersection (`ray_round_cone`, r_a -> r_b) for conical fangs,
//!     curved black keratin dorsal spine horns, hooked claws, and organic tapering limbs!
//!   - Exact analytical Oriented 3D Solid Box (`ray_obb`) for solid swept delta-wing stealth jets, canted tail fins,
//!     angular sloped-wedge matte-charcoal armored tanks & wrecks, steel track link, and faceted trooper armor!
//!   - Real volumetric turbulent plasma fire column & radial shockwave cannon muzzle starbursts (ZERO solid pills!)
//!   - High-contrast steep snow-streaked Alpine mountain walls (`abs(x) > 135m`) & frost rim lighting!

use bytemuck::{Pod, Zeroable};
use std::time::Instant;
use wgpu::util::DeviceExt;

use crate::lisp_film::{CameraEval, FilmSpec};
use crate::native_ffi::ArcticPcgAssets;
use crate::whiteout_sim::{ActorGroupGpu, CapsuleGpu, FrameWorldState, ObbGpu};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CinemaUniforms {
    cam_pos: [f32; 4],    // xyz = pos, w = fov_y_rad
    cam_fwd: [f32; 4],    // xyz = fwd, w = focus_dist
    cam_right: [f32; 4],  // xyz = right (with Dutch roll!), w = aperture
    cam_up: [f32; 4],     // xyz = up (with Dutch roll!), w = time_s
    sky_zen: [f32; 4],    // rgb = sky zenith, w = exposure
    sky_hor: [f32; 4],    // rgb = sky horizon, w = fog_density
    sun_dir: [f32; 4],    // xyz = cloud_break_dir, w = wind_strength
    eye_pos: [f32; 4],    // xyz = eye_center, w = eye_radius
    eye_gaze: [f32; 4],   // xyz = normalized gaze dir, w = lid_open
    fire_l: [f32; 4],     // xyz = fire_pos, w = fire_intensity
    flash_l: [f32; 4],    // xyz = flash_pos, w = flash_intensity
    special: [f32; 4],    // x = snow_veil, y = jet_reflect_x, z = head_yaw, w = shot_id_f
    params: [u32; 4],     // x = width, y = height, z = spp, w = y_offset
    counts: [u32; 4],     // x = num_groups, y = render_mode (0..4), z = frame_idx, w = show_eye_flag
    extra: [u32; 4],      // x = num_obbs, y = pad, z = pad, w = pad
}

const WGSL_WHITEOUT: &str = r#"
struct CinemaUniforms {
    cam_pos: vec4<f32>,
    cam_fwd: vec4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    sky_zen: vec4<f32>,
    sky_hor: vec4<f32>,
    sun_dir: vec4<f32>,
    eye_pos: vec4<f32>,
    eye_gaze: vec4<f32>,
    fire_l: vec4<f32>,
    flash_l: vec4<f32>,
    special: vec4<f32>,
    params: vec4<u32>,
    counts: vec4<u32>,
    extra: vec4<u32>,
};

struct CapsulePrim {
    a_ra: vec4<f32>,
    b_rb: vec4<f32>,
    color_rough: vec4<f32>,
    info: vec4<f32>,
};

struct ObbPrim {
    center_mat: vec4<f32>,
    ax_hx: vec4<f32>,
    ay_hy: vec4<f32>,
    az_hz: vec4<f32>,
    color_rough: vec4<f32>,
    info: vec4<f32>,
};

struct ActorGroup {
    mn_start: vec4<f32>,
    mx_count: vec4<f32>,
};

struct TexSample {
    ar: vec4<f32>,
    na: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: CinemaUniforms;
@group(0) @binding(1) var<storage, read> valley_h: array<f32>;
@group(0) @binding(2) var<storage, read> atlas_ar: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> atlas_na: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> dyn_caps: array<CapsulePrim>;
@group(0) @binding(5) var<storage, read> actor_groups: array<ActorGroup>;
@group(0) @binding(6) var<storage, read> dyn_obbs: array<ObbPrim>;
@group(0) @binding(7) var<storage, read_write> out_rgba: array<u32>;

const PI: f32 = 3.14159265359;
const TEX_SZ: u32 = 512u;
const VAL_N: u32 = 256u;

fn pcg_u32(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand01(seed: ptr<function, u32>) -> f32 {
    *seed = pcg_u32(*seed);
    return f32(*seed & 0x00FFFFFFu) / 16777216.0;
}

fn vnoise2(p: vec2<f32>) -> f32 {
    let i = vec2<i32>(floor(p));
    let f = fract(p);
    let s = f * f * (3.0 - 2.0 * f);
    let h00 = f32(pcg_u32(u32(i.x * 73856093 ^ i.y * 19349663)) & 0xFFFFu) / 65535.0;
    let h10 = f32(pcg_u32(u32((i.x + 1) * 73856093 ^ i.y * 19349663)) & 0xFFFFu) / 65535.0;
    let h01 = f32(pcg_u32(u32(i.x * 73856093 ^ (i.y + 1) * 19349663)) & 0xFFFFu) / 65535.0;
    let h11 = f32(pcg_u32(u32((i.x + 1) * 73856093 ^ (i.y + 1) * 19349663)) & 0xFFFFu) / 65535.0;
    return mix(mix(h00, h10, s.x), mix(h01, h11, s.x), s.y);
}

fn fbm2(p: vec2<f32>) -> f32 {
    return 0.55 * vnoise2(p) + 0.30 * vnoise2(p * 2.09 + vec2<f32>(5.3, 1.7)) + 0.15 * vnoise2(p * 4.31 + vec2<f32>(2.1, 8.9));
}

fn sample_f90(kind: u32, uv: vec2<f32>) -> TexSample {
    let k = min(kind, 5u);
    let fu = fract(uv.x) * f32(TEX_SZ);
    let fv = fract(uv.y) * f32(TEX_SZ);
    let x0 = u32(floor(fu)) & 511u;
    let y0 = u32(floor(fv)) & 511u;
    let x1 = (x0 + 1u) & 511u;
    let y1 = (y0 + 1u) & 511u;
    let tx = fract(fu);
    let ty = fract(fv);
    let base = k * TEX_SZ * TEX_SZ;
    let i00 = base + y0 * TEX_SZ + x0;
    let i10 = base + y0 * TEX_SZ + x1;
    let i01 = base + y1 * TEX_SZ + x0;
    let i11 = base + y1 * TEX_SZ + x1;
    let ar = mix(mix(atlas_ar[i00], atlas_ar[i10], tx), mix(atlas_ar[i01], atlas_ar[i11], tx), ty);
    let na = mix(mix(atlas_na[i00], atlas_na[i10], tx), mix(atlas_na[i01], atlas_na[i11], tx), ty);
    return TexSample(ar, na);
}

fn sample_valley_h(wx: f32, wz: f32) -> f32 {
    let u_c = clamp((wx + 700.0) / 1400.0, 0.0, 0.996) * f32(VAL_N - 1u);
    let v_c = clamp((wz + 700.0) / 1400.0, 0.0, 0.996) * f32(VAL_N - 1u);
    let ix = u32(floor(u_c));
    let iz = u32(floor(v_c));
    let fx = fract(u_c);
    let fz = fract(v_c);
    let h00 = valley_h[iz * VAL_N + ix];
    let h10 = valley_h[iz * VAL_N + ix + 1u];
    let h01 = valley_h[(iz + 1u) * VAL_N + ix];
    let h11 = valley_h[(iz + 1u) * VAL_N + ix + 1u];
    return mix(mix(h00, h10, fx), mix(h01, h11, fx), fz);
}

fn valley_normal(wx: f32, wz: f32) -> vec3<f32> {
    let e = 3.2;
    let hx = sample_valley_h(wx + e, wz) - sample_valley_h(wx - e, wz);
    let hz = sample_valley_h(wx, wz + e) - sample_valley_h(wx, wz - e);
    return normalize(vec3<f32>(-hx, 2.0 * e, -hz));
}

fn ray_aabb_t(ro: vec3<f32>, inv_d: vec3<f32>, mn: vec3<f32>, mx: vec3<f32>, t_max: f32) -> f32 {
    let t1 = (mn - ro) * inv_d;
    let t2 = (mx - ro) * inv_d;
    let tmin3 = min(t1, t2);
    let tmax3 = max(t1, t2);
    let tmin = max(max(tmin3.x, tmin3.y), tmin3.z);
    let tmax = min(min(tmax3.x, tmax3.y), tmax3.z);
    if (tmax >= max(tmin, 0.001) && tmin < t_max) {
        return select(tmax, tmin, tmin > 0.001);
    }
    return -1.0;
}

fn ray_sphere(ro: vec3<f32>, rd: vec3<f32>, c: vec3<f32>, r: f32) -> f32 {
    let oc = ro - c;
    let b = dot(oc, rd);
    let h = b * b - (dot(oc, oc) - r * r);
    if (h < 0.0) { return -1.0; }
    let t = -b - sqrt(h);
    return select(-1.0, t, t > 0.002);
}

// EXACT ANALYTICAL TAPERED ROUND-CONE INTERSECTION (returns vec4(t, nx, ny, nz), t < 0 if miss!)
fn ray_round_cone(ro: vec3<f32>, rd: vec3<f32>, pa: vec3<f32>, r1: f32, pb: vec3<f32>, r2: f32) -> vec4<f32> {
    let ba = pb - pa;
    let oa = ro - pa;
    let m0 = dot(ba, ba);
    let rr = r1 - r2;
    let d2 = m0 - rr * rr;

    var best_t = 1e20;
    var best_n = vec3<f32>(0.0, 1.0, 0.0);

    // 1. Tapered cone body (exact convex-hull tangent cone!)
    if (m0 > 1e-6 && d2 > 1e-5) {
        let m1 = dot(ba, oa);
        let m2 = dot(ba, rd);
        let m3 = dot(rd, oa);
        let m5 = dot(oa, oa);
        let k2 = d2 - m2 * m2;
        let k1 = d2 * m3 - m1 * m2 + m2 * rr * r1;
        let k0 = d2 * m5 - m1 * m1 + m1 * rr * r1 * 2.0 - m0 * r1 * r1;
        let h = k1 * k1 - k2 * k0;
        if (h >= 0.0 && abs(k2) > 1e-7) {
            let sq = sqrt(h);
            let t = select((-k1 + sq) / k2, (-k1 - sq) / k2, k2 > 0.0);
            if (t > 0.002 && t < best_t) {
                let yb = m1 + t * m2 - r1 * rr;
                if (yb > 0.0 && yb < d2) {
                    best_t = t;
                    best_n = normalize(d2 * (oa + t * rd) - ba * yb);
                }
            }
        }
    }

    // 2. Sphere cap A
    let ta = ray_sphere(ro, rd, pa, r1);
    if (ta > 0.002 && ta < best_t) {
        best_t = ta;
        best_n = normalize((ro + rd * ta) - pa);
    }

    // 3. Sphere cap B
    let tb = ray_sphere(ro, rd, pb, r2);
    if (tb > 0.002 && tb < best_t) {
        best_t = tb;
        best_n = normalize((ro + rd * tb) - pb);
    }

    if (best_t < 1e19) {
        return vec4<f32>(best_t, best_n);
    }
    return vec4<f32>(-1.0, 0.0, 1.0, 0.0);
}

// EXACT ANALYTICAL ORIENTED 3D SOLID BOX INTERSECTION (returns vec4(t, nx, ny, nz), t < 0 if miss!)
fn ray_obb(ro: vec3<f32>, rd: vec3<f32>, obb: ObbPrim) -> vec4<f32> {
    let oc = ro - obb.center_mat.xyz;
    let ax = obb.ax_hx.xyz;
    let ay = obb.ay_hy.xyz;
    let az = obb.az_hz.xyz;
    let hs = vec3<f32>(obb.ax_hx.w, obb.ay_hy.w, obb.az_hz.w);

    let lo = vec3<f32>(dot(oc, ax), dot(oc, ay), dot(oc, az));
    let ld = vec3<f32>(dot(rd, ax), dot(rd, ay), dot(rd, az));
    let inv_ld = 1.0 / select(ld, vec3<f32>(1e-7), abs(ld) < vec3<f32>(1e-7));

    let t1 = (-hs - lo) * inv_ld;
    let t2 = (hs - lo) * inv_ld;
    let tmin3 = min(t1, t2);
    let tmax3 = max(t1, t2);
    let tmin = max(max(tmin3.x, tmin3.y), tmin3.z);
    let tmax = min(min(tmax3.x, tmax3.y), tmax3.z);

    if (tmax >= max(tmin, 0.002) && tmin > 0.002) {
        var n: vec3<f32>;
        if (tmin3.x >= tmin3.y && tmin3.x >= tmin3.z) {
            n = ax * select(1.0, -1.0, ld.x > 0.0);
        } else if (tmin3.y >= tmin3.z) {
            n = ay * select(1.0, -1.0, ld.y > 0.0);
        } else {
            n = az * select(1.0, -1.0, ld.z > 0.0);
        }
        return vec4<f32>(tmin, n);
    }
    return vec4<f32>(-1.0, 0.0, 1.0, 0.0);
}

struct HitInfo {
    t: f32,
    n: vec3<f32>,
    albedo: vec3<f32>,
    rough: f32,
    metal: f32,
    emissive: vec3<f32>,
    ao: f32,
    hit_kind: u32, // 0=sky, 1=ice_plane, 2=mountains, 3=cyclops_eye, 4=round_cone, 5=obb
    group_id: u32,
    mat_id: u32,
};

fn matte_color(g: u32) -> vec3<f32> {
    // Exact cth9191/cpp-motion-guide preview.hlsl semantic group matte palette!
    if (g == 0u || g == 11u) { return vec3<f32>(0.02, 0.03, 0.04); }
    if (g == 1u) { return vec3<f32>(0.10, 0.15, 0.20); }
    if (g == 2u) { return vec3<f32>(0.86, 0.28, 0.17); }
    if (g == 4u) { return vec3<f32>(1.00, 0.795, 0.425); }
    if (g == 8u) { return vec3<f32>(0.16, 0.85, 0.83); }
    if (g == 9u) { return vec3<f32>(0.18, 0.47, 0.74); }
    return vec3<f32>(0.51, 0.30, 0.64);
}

fn eval_sky(rd: vec3<f32>) -> vec3<f32> {
    let sun_d = normalize(u.sun_dir.xyz);
    let up_t = clamp(rd.y * 2.2, 0.0, 1.0);
    var col = mix(u.sky_hor.xyz, u.sky_zen.xyz, pow(up_t, 0.62));
    // Single pale bright break in the brooding Arctic cloud deck high on the right!
    let sdot = max(dot(rd, sun_d), 0.0);
    col += vec3<f32>(0.96, 0.98, 1.00) * (pow(sdot, 5.5) * 0.44 + pow(sdot, 38.0) * 1.40);
    if (rd.y > 0.02) {
        let cuv = rd.xz / (rd.y + 0.16) * 0.90 + vec2<f32>(u.cam_up.w * 0.02, 0.0);
        let cl = fbm2(cuv);
        col *= (0.80 + 0.34 * cl);
    }
    return col;
}

fn trace_shadow(ro: vec3<f32>, rd: vec3<f32>, t_max: f32) -> bool {
    let inv_d = 1.0 / select(rd, vec3<f32>(1e-6), abs(rd) < vec3<f32>(1e-6));
    if (u.counts.w != 0u) {
        let te = ray_sphere(ro, rd, u.eye_pos.xyz, u.eye_pos.w);
        if (te > 0.05 && te < t_max) { return true; }
    }
    let ng = u.counts.x;
    for (var g = 0u; g < ng; g += 1u) {
        let grp = actor_groups[g];
        if (ray_aabb_t(ro, inv_d, grp.mn_start.xyz, grp.mx_count.xyz, t_max) < 0.0) { continue; }
        let st = u32(grp.mn_start.w);
        let cnt = u32(grp.mx_count.w);
        for (var i = 0u; i < cnt; i += 1u) {
            let c = dyn_caps[st + i];
            let mk = u32(c.info.x + 0.5);
            if (mk == 7u) { continue; }
            let rc = ray_round_cone(ro, rd, c.a_ra.xyz, c.a_ra.w, c.b_rb.xyz, c.b_rb.w);
            if (rc.x > 0.01 && rc.x < t_max) { return true; }
        }
    }
    let n_obbs = u.extra.x;
    for (var oi = 0u; oi < n_obbs; oi += 1u) {
        let obb = dyn_obbs[oi];
        let rh = ray_obb(ro, rd, obb);
        if (rh.x > 0.01 && rh.x < t_max) { return true; }
    }
    return false;
}

fn shade_material_common(
    hit: ptr<function, HitInfo>,
    p: vec3<f32>,
    gn: vec3<f32>,
    mk: u32,
    grp: u32,
    base_col: vec3<f32>,
    base_rough: f32,
    base_metal: f32,
    fast_mode: bool,
) {
    (*hit).group_id = grp;
    (*hit).mat_id = mk;
    (*hit).n = gn;
    if (fast_mode) {
        (*hit).albedo = base_col;
        (*hit).rough = 0.7;
        if (mk == 7u) { (*hit).emissive = base_col * 2.5; }
        return;
    }

    if (mk == 2u) {
        // Matte Dark Charcoal Armor Steel (Tanks, Wrecks, Soldier Armor, Track Link!)
        let s = sample_f90(2u, vec2<f32>(p.x + p.z, p.y) * 0.35);
        (*hit).albedo = base_col * mix(vec3<f32>(0.82), s.ar.xyz * 4.2, 0.42);
        (*hit).rough = clamp(base_rough * (0.75 + 0.42 * s.ar.w), 0.28, 0.92);
        (*hit).metal = max(base_metal, 0.38);
        (*hit).ao = s.na.w;
    } else if (mk == 3u) {
        // Scuffed Bone-White Winter Trooper Ceramic Armor & Markings
        let s = sample_f90(3u, vec2<f32>(p.x + p.z, p.y) * 1.45);
        (*hit).albedo = base_col * mix(vec3<f32>(0.88), s.ar.xyz * 1.24, 0.52);
        (*hit).rough = clamp(base_rough * (0.75 + 0.45 * s.ar.w), 0.26, 0.85);
        (*hit).metal = base_metal;
        (*hit).ao = s.na.w;
    } else if (mk == 4u) {
        // Weathered Charcoal-Grey Folded Elephant-Seal Leviathan Hide!
        let s = sample_f90(4u, vec2<f32>(atan2(gn.z, gn.x) * 1.5, p.y * 0.025));
        (*hit).albedo = base_col * mix(vec3<f32>(0.72), s.ar.xyz * 2.15, 0.72);
        (*hit).rough = clamp(s.ar.w, 0.62, 0.94);
        (*hit).ao = s.na.w;
        let up_r = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(gn.y) > 0.9);
        let t1 = normalize(cross(gn, up_r));
        let t2 = cross(gn, t1);
        (*hit).n = normalize(gn + (t1 * s.na.x + t2 * s.na.y) * 0.48);
    } else if (mk == 5u) {
        // Uneven Yellowed Ivory Conical Fangs (stained darker at gum base, glossy ivory tip!)
        let stain = clamp((p.y - 16.0) * 0.04, 0.55, 1.08);
        (*hit).albedo = base_col * stain;
        (*hit).rough = base_rough;
        (*hit).metal = 0.04;
    } else if (mk == 6u) {
        // Polished Dark Black Keratin Dorsal Spine Horns & Hooked Claws!
        (*hit).albedo = base_col;
        (*hit).rough = base_rough;
        (*hit).metal = 0.14;
    } else if (mk == 7u) {
        // Emissive (Amber Visor Slit, Jet Afterburner Exhaust!)
        (*hit).albedo = base_col;
        (*hit).rough = 0.16;
        (*hit).emissive = base_col * base_rough;
    } else if (mk == 8u) {
        // Deep Dark Smoked-Obsidian Curved Mirror Helmet Visor Glass & Jet Canopy!
        (*hit).albedo = base_col;
        (*hit).rough = 0.022;
        (*hit).metal = 0.12;
        if (grp == 4u && u.special.w < 1.5) {
            // Shot 1 curved dark obsidian visor reflection: crisp orange fire on right + dark swept-delta Jet #1 + white contrail across brooding winter sky!
            let refl_p = vec2<f32>((p.z - 0.04) * 10.5, (p.y - 1.405) * 14.5);
            let fire_d = refl_p - vec2<f32>(0.52, -0.22);
            let fire_flk = 0.85 + 0.30 * fbm2(refl_p * 5.0 + vec2<f32>(0.0, -u.cam_up.w * 4.0));
            let fire_spot = exp(-dot(fire_d, fire_d) * 5.2) * u.fire_l.w * fire_flk;
            // Crisp dark swept-delta stealth fighter jet silhouette streaking right -> left across upper visor reflection!
            let jd = refl_p - vec2<f32>(u.special.y * 0.42, 0.24);
            let fuselage = smoothstep(0.16, 0.05, length(jd * vec2<f32>(0.42, 4.2)));
            let wing = smoothstep(0.19, 0.05, length((jd - vec2<f32>(0.08, 0.0)) * vec2<f32>(1.4, 0.90)));
            let tail = smoothstep(0.09, 0.03, length((jd - vec2<f32>(0.26, 0.06)) * vec2<f32>(1.7, 1.5)));
            let jet_sil = max(fuselage, max(wing, tail));
            let sky_band = smoothstep(-0.35, 0.65, refl_p.y) * 0.14;
            (*hit).emissive += vec3<f32>(0.50, 0.62, 0.74) * sky_band * (1.0 - jet_sil * 0.98);
            (*hit).emissive += vec3<f32>(1.00, 0.40, 0.06) * fire_spot * 2.4 * (1.0 - jet_sil * 0.90);
            // Crisp white exhaust contrail trailing behind Jet #1 across the dark obsidian glass!
            let trail = smoothstep(0.055, 0.008, abs(jd.y)) * smoothstep(0.10, 0.28, jd.x) * exp(-max(jd.x - 0.1, 0.0) * 1.6);
            (*hit).emissive += vec3<f32>(0.88, 0.92, 0.98) * trail * 0.58;
        }
    } else if (mk == 9u) {
        // Matte Stealth Fighter Jet Composite Airframe!
        let s = sample_f90(2u, vec2<f32>(p.x + p.z, p.y) * 0.22);
        (*hit).albedo = base_col * mix(vec3<f32>(0.88), s.ar.xyz * 3.8, 0.30);
        (*hit).rough = base_rough;
        (*hit).metal = max(base_metal, 0.62);
    } else {
        (*hit).albedo = base_col;
        (*hit).rough = base_rough;
        (*hit).metal = base_metal;
    }
}

fn trace_scene(ro: vec3<f32>, rd: vec3<f32>, t_max: f32, fast_mode: bool) -> HitInfo {
    var hit: HitInfo;
    hit.t = t_max;
    hit.hit_kind = 0u;
    hit.group_id = 0u;
    hit.mat_id = 0u;
    hit.ao = 1.0;
    hit.metal = 0.0;
    hit.rough = 0.7;
    hit.albedo = vec3<f32>(0.5);
    hit.emissive = vec3<f32>(0.0);
    hit.n = vec3<f32>(0.0, 1.0, 0.0);

    let inv_d = 1.0 / select(rd, vec3<f32>(1e-6), abs(rd) < vec3<f32>(1e-6));

    // 1. Frozen Alpine Lake Ice Plane (y = 0)
    if (rd.y < -1e-4 && ro.y > 0.0) {
        let ti = -ro.y / rd.y;
        if (ti > 0.002 && ti < hit.t) {
            hit.t = ti;
            hit.hit_kind = 1u;
            hit.group_id = 0u;
        }
    }

    // 2. Fortran 2018 Towering Steep Snow-Streaked Alpine Mountain Walls (abs(x) > 135m or z < -290m!)
    if (!fast_mode && rd.y > -0.25 && rd.y < 0.72) {
        var tm = 42.0;
        let t_lim = min(hit.t, 920.0);
        for (var s = 0u; s < 52u; s += 1u) {
            if (tm >= t_lim) { break; }
            let mp = ro + rd * tm;
            if (abs(mp.x) > 135.0 || mp.z < -290.0) {
                let h = sample_valley_h(mp.x, mp.z);
                if (h > 1.2 && mp.y < h) {
                    var lo = max(42.0, tm - 18.0);
                    var hi = tm;
                    for (var b = 0u; b < 4u; b += 1u) {
                        let mid = 0.5 * (lo + hi);
                        let pm = ro + rd * mid;
                        if (pm.y < sample_valley_h(pm.x, pm.z)) { hi = mid; } else { lo = mid; }
                    }
                    hit.t = hi;
                    hit.hit_kind = 2u;
                    hit.group_id = 1u;
                    break;
                }
            }
            tm += 12.0 + tm * 0.036;
        }
    }

    // 3. Analytical Colossal Cyclops Eyeball Sphere (Fortran Texture #5: Deep Crimson Iris + Radial Veins!)
    if (u.counts.w != 0u) {
        let te = ray_sphere(ro, rd, u.eye_pos.xyz, u.eye_pos.w);
        if (te > 0.05 && te < hit.t) {
            hit.t = te;
            hit.hit_kind = 3u;
            hit.group_id = 8u;
        }
    }

    // 4. Per-Actor AABB-Guarded Tapered Round Cones (Leviathan Body/Horns/Fangs/Claws, Limbs, Barrels, Exhaust!)
    var cap_idx: i32 = -1;
    var best_n = vec3<f32>(0.0, 1.0, 0.0);
    let ng = u.counts.x;
    for (var g = 0u; g < ng; g += 1u) {
        let grp = actor_groups[g];
        if (ray_aabb_t(ro, inv_d, grp.mn_start.xyz, grp.mx_count.xyz, hit.t) < 0.0) { continue; }
        let st = u32(grp.mn_start.w);
        let cnt = u32(grp.mx_count.w);
        for (var i = 0u; i < cnt; i += 1u) {
            let idx = st + i;
            let c = dyn_caps[idx];
            let rc = ray_round_cone(ro, rd, c.a_ra.xyz, c.a_ra.w, c.b_rb.xyz, c.b_rb.w);
            if (rc.x > 0.002 && rc.x < hit.t) {
                hit.t = rc.x;
                hit.hit_kind = 4u;
                cap_idx = i32(idx);
                best_n = rc.yzw;
            }
        }
    }

    // 5. Exact Oriented 3D Solid Boxes (Solid Delta-Wing Stealth Jets, Wedge Tanks, Wrecks, Track Link, Trooper Plates!)
    var obb_idx: i32 = -1;
    let n_obbs = u.extra.x;
    for (var oi = 0u; oi < n_obbs; oi += 1u) {
        let obb = dyn_obbs[oi];
        let rh = ray_obb(ro, rd, obb);
        if (rh.x > 0.002 && rh.x < hit.t) {
            hit.t = rh.x;
            hit.hit_kind = 5u;
            obb_idx = i32(oi);
            best_n = rh.yzw;
        }
    }

    if (hit.hit_kind == 0u) { return hit; }
    let p = ro + rd * hit.t;

    if (hit.hit_kind == 1u) {
        // Scoured Glacial Ice & Wind-Drifted Snow Sastrugi!
        hit.n = vec3<f32>(0.0, 1.0, 0.0);
        if (fast_mode) {
            hit.albedo = vec3<f32>(0.68, 0.73, 0.78);
            hit.rough = 0.8;
        } else {
            let ice_s = sample_f90(0u, p.xz * 0.14);
            let snow_s = sample_f90(1u, p.xz * 0.09);
            let drift = smoothstep(0.36, 0.68, fbm2(p.xz * vec2<f32>(0.025, 0.065) + vec2<f32>(1.4, 3.1)));
            hit.albedo = mix(ice_s.ar.xyz * 0.82, snow_s.ar.xyz * 0.96, drift);
            hit.rough = mix(ice_s.ar.w, snow_s.ar.w, drift);
            hit.ao = mix(ice_s.na.w, snow_s.na.w, drift);
            let tn = normalize(mix(ice_s.na.xyz, snow_s.na.xyz, drift) * vec3<f32>(0.55, 0.55, 1.0));
            hit.n = normalize(vec3<f32>(tn.x, max(tn.z, 0.25), tn.y));
        }
    } else if (hit.hit_kind == 2u) {
        // Steep Dramatic Black Basalt Snow-Streaked Alpine Mountain Walls (crisp exposed dark cliffs + bright snow couloirs!)
        let gn = valley_normal(p.x, p.z);
        hit.n = gn;
        let streak = fbm2(vec2<f32>(p.x * 0.032 + p.y * 0.018, p.z * 0.032));
        let snow_mask = smoothstep(0.62, 0.82, gn.y + 0.28 * streak);
        let rock_col = vec3<f32>(0.032, 0.044, 0.062) * (0.72 + 0.52 * fbm2(p.xz * 0.055));
        let snow_col = vec3<f32>(0.82, 0.86, 0.90);
        hit.albedo = mix(rock_col, snow_col, snow_mask);
        hit.rough = mix(0.86, 0.68, snow_mask);
    } else if (hit.hit_kind == 3u) {
        // COLOSSAL 70m CYCLOPS EYEBALL WITH SEAMLESS SPHERICAL AZIMUTHAL MAPPING (ZERO UV CLAMPING STREAKS!)
        let gn = normalize(p - u.eye_pos.xyz);
        hit.n = gn;
        hit.mat_id = 5u;
        if (fast_mode) {
            let gd = dot(gn, normalize(u.eye_gaze.xyz));
            hit.albedo = select(vec3<f32>(0.78, 0.77, 0.74), select(vec3<f32>(0.52, 0.06, 0.06), vec3<f32>(0.02, 0.02, 0.02), gd > 0.985), gd > 0.89);
            hit.rough = 0.22;
        } else {
            let gz = normalize(u.eye_gaze.xyz);
            let up_r = vec3<f32>(0.0, 1.0, 0.0);
            let gx = normalize(cross(up_r, gz));
            let gy = cross(gz, gx);
            let lx = dot(gn, gx);
            let ly = dot(gn, gy);
            let lz = dot(gn, gz);
            // Smooth spherical angular projection (never clamps into stripes at grazing side angles like Shot 8!)
            let az = atan2(lx, max(lz, 0.02));
            let el = asin(clamp(ly, -0.995, 0.995));
            let r_ang = length(vec2<f32>(az, el));
            let uv = vec2<f32>(0.5 + az * 0.44, 0.5 - el * 0.44);
            let s = sample_f90(5u, clamp(uv, vec2<f32>(0.02), vec2<f32>(0.98)));
            let clean_sclera = vec3<f32>(0.74, 0.72, 0.68);
            let edge_fade = smoothstep(1.08, 0.82, r_ang) * smoothstep(-0.05, 0.14, lz);
            hit.albedo = mix(clean_sclera, s.ar.xyz, edge_fade);
            hit.rough = mix(0.24, s.ar.w, edge_fade);
            hit.ao = mix(0.85, s.na.w, edge_fade);
            let lid_sh = smoothstep(0.84, 0.28, gn.y) * smoothstep(-0.86, -0.30, gn.y);
            hit.ao *= (0.30 + 0.70 * lid_sh);
        }
    } else if (hit.hit_kind == 4u) {
        let c = dyn_caps[u32(cap_idx)];
        let mk = u32(c.info.x + 0.5);
        let grp = u32(c.info.y + 0.5);
        shade_material_common(&hit, p, best_n, mk, grp, c.color_rough.xyz, c.color_rough.w, 0.06, fast_mode);
    } else {
        let obb = dyn_obbs[u32(obb_idx)];
        let mk = u32(obb.center_mat.w + 0.5);
        let grp = u32(obb.info.x + 0.5);
        shade_material_common(&hit, p, best_n, mk, grp, obb.color_rough.xyz, obb.color_rough.w, obb.info.y, fast_mode);
    }
    return hit;
}

fn eval_brdf(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, albedo: vec3<f32>, rough: f32, metal: f32) -> vec3<f32> {
    let ndl = max(dot(n, l), 0.0);
    if (ndl <= 0.0) { return vec3<f32>(0.0); }
    let ndv = max(dot(n, v), 0.001);
    let h = normalize(v + l);
    let ndh = max(dot(n, h), 0.0);
    let vdh = max(dot(v, h), 0.0);
    let a = max(rough * rough, 0.006);
    let a2 = a * a;
    let den = ndh * ndh * (a2 - 1.0) + 1.0;
    let D = a2 / (PI * den * den + 1e-5);
    let k = (rough + 1.0) * (rough + 1.0) * 0.125;
    let G = (ndv / (ndv * (1.0 - k) + k)) * (ndl / (ndl * (1.0 - k) + k));
    let f0 = mix(vec3<f32>(0.04), albedo, metal);
    let F = f0 + (1.0 - f0) * pow(clamp(1.0 - vdh, 0.0, 1.0), 5.0);
    let spec = (D * G * F) / max(4.0 * ndv * ndl, 0.001);
    let kd = (1.0 - F) * (1.0 - metal);
    return (kd * albedo / PI + spec) * ndl;
}

fn shade_arctic(hit: HitInfo, p: vec3<f32>, v: vec3<f32>, do_shadow: bool) -> vec3<f32> {
    var col = hit.emissive;
    let sun_d = normalize(u.sun_dir.xyz);

    // 1. Overcast Winter Cloud-Break Key Light
    if (dot(hit.n, sun_d) > 0.0) {
        var vis = 1.0;
        if (do_shadow && trace_shadow(p + hit.n * 0.04, sun_d, 260.0)) {
            vis = 0.20;
        }
        col += eval_brdf(hit.n, v, sun_d, hit.albedo, hit.rough, hit.metal) * vec3<f32>(1.52, 1.62, 1.74) * vis;
    }

    // 2. Cold Arctic Hemisphere Sky Ambient + Glacial Ice Bounce Fill
    let sky_w = hit.n.y * 0.5 + 0.5;
    let amb = mix(vec3<f32>(0.11, 0.15, 0.19), vec3<f32>(0.38, 0.45, 0.54), sky_w);
    col += hit.albedo * amb * (0.46 * hit.ao * (1.0 - hit.metal * 0.65));

    // 3. Crisp Cold Frost Rim-Light on Dark Leviathan Hide & Curved Black Dorsal Horns!
    if (hit.group_id == 8u && (hit.mat_id == 4u || hit.mat_id == 6u)) {
        let ndv = max(dot(hit.n, v), 0.0);
        let rim = pow(1.0 - ndv, 3.2) * clamp(hit.n.y * 0.5 + 0.55, 0.1, 1.0);
        col += vec3<f32>(0.42, 0.52, 0.62) * rim * select(0.32, 0.65, hit.mat_id == 6u);
    }

    // 4. Dynamic Flickering Orange Firelight from Burning Tank Wreck #1!
    let to_f = u.fire_l.xyz - p;
    let df2 = dot(to_f, to_f);
    if (df2 < 420.0 && u.fire_l.w > 0.01) {
        let df = sqrt(df2);
        let lf = to_f / max(df, 0.01);
        col += eval_brdf(hit.n, v, lf, hit.albedo, hit.rough, hit.metal) * vec3<f32>(1.00, 0.40, 0.07) * (18.5 * u.fire_l.w / (df2 + 1.1));
    }

    // 5. Dynamic Blinding Cannon Muzzle Flash Illumination (Shots 9 & 10!)
    if (u.flash_l.w > 0.02) {
        let to_fl = u.flash_l.xyz - p;
        let dfl2 = dot(to_fl, to_fl);
        if (dfl2 < 4200.0) {
            let dfl = sqrt(dfl2);
            let lfl = to_fl / max(dfl, 0.01);
            col += eval_brdf(hit.n, v, lfl, hit.albedo, hit.rough, hit.metal) * vec3<f32>(1.00, 0.56, 0.14) * (420.0 * u.flash_l.w / (dfl2 + 10.0));
        }
    }

    // 6. Crisp Sky-Break Specular Corneal / Visor / Ice Sheen (smoked obsidian visor keeps dark contrast!)
    if (hit.rough < 0.24) {
        let rdir = reflect(-v, hit.n);
        let ndv = max(dot(hit.n, v), 0.0);
        let f0 = mix(vec3<f32>(0.04), hit.albedo, hit.metal);
        let fres = f0 + (1.0 - f0) * pow(1.0 - ndv, 5.0);
        let env = eval_sky(rdir);
        let refl_gain = select(1.05, 0.08, hit.mat_id == 8u);
        col += env * fres * (1.0 - hit.rough * 3.0) * refl_gain;
    }
    return col;
}

// Volumetric Turbulent Plasma Fire Column + Cannon Muzzle Starburst + Arctic Blizzard Atmosphere!
fn apply_blizzard_atmosphere(col_in: vec3<f32>, ro: vec3<f32>, rd: vec3<f32>, hit_t: f32, px: f32, py: f32, w: f32, h: f32) -> vec3<f32> {
    var col = col_in;
    let time = u.cam_up.w;
    let fog_d = u.sky_hor.w;
    let fog_col = mix(u.sky_hor.xyz, vec3<f32>(0.80, 0.85, 0.89), 0.40);

    // 1. Exponential Arctic Distance Fog + Low Glacial Spindrift Haze Band (preserves crimson iris & black basalt peaks!)
    let eff_t = min(hit_t, 880.0);
    let dist_scale = select(0.0021, 0.00058, u.special.w > 10.5);
    var fog_f = 1.0 - exp(-eff_t * dist_scale * (0.38 + 1.45 * fog_d));
    let p_end = ro + rd * min(hit_t, 160.0);
    let low_band = exp(-max(p_end.y, 0.0) * 0.26) * smoothstep(10.0, 62.0, eff_t) * (0.20 * u.sun_dir.w);
    let max_fog = select(0.76, 0.84, hit_t > 520.0);
    fog_f = clamp(fog_f + low_band, 0.0, max_fog);
    col = mix(col, fog_col, fog_f);

    // 2. REAL VOLUMETRIC TURBULENT PLASMA FIRE COLUMN ON BURNING WRECK #1 (ZERO solid spheres!)
    if (u.fire_l.w > 0.05 && u.special.w > 1.5 && u.special.w != 8.0) {
        let f_base = u.fire_l.xyz;
        for (var k = 0u; k < 4u; k += 1u) {
            let kf = f32(k);
            let fc = f_base + vec3<f32>(
                kf * 0.36 + sin(time * 9.5 + kf * 2.1) * 0.14,
                kf * 0.56 - 0.12,
                -kf * 0.09 + cos(time * 7.8 + kf * 1.7) * 0.08
            );
            let t_cl = dot(fc - ro, rd);
            if (t_cl > 0.15 && t_cl < hit_t + 0.55) {
                let d_vec = (ro + rd * t_cl) - fc;
                let r_rad = 0.72 - kf * 0.11;
                let d_norm = length(d_vec * vec3<f32>(1.0, 0.72, 1.0)) / r_rad;
                if (d_norm < 2.8) {
                    let turb = fbm2(vec2<f32>(d_vec.x * 2.8 + time * 4.5, d_vec.y * 2.4 - time * 9.2 + kf * 3.1));
                    let core = exp(-d_norm * d_norm * (2.6 - 1.1 * turb));
                    let halo = exp(-d_norm * 1.65) * 0.24;
                    let c_flame = mix(vec3<f32>(2.40, 0.42, 0.04), vec3<f32>(4.20, 2.30, 0.65), clamp(core * 1.4 - kf * 0.16, 0.0, 1.0));
                    // Boost visibility slightly at Far Shore distance so the orange fire reads as a vivid point on the white ice!
                    let far_boost = select(1.0, 2.8, u.special.w > 10.5);
                    col += (c_flame * core * 0.62 + vec3<f32>(1.25, 0.36, 0.06) * halo) * u.fire_l.w * far_boost;
                }
            }
        }
    }

    // 3. REAL VOLUMETRIC CANNON MUZZLE STARBURST & SHOCK PLUME (Shots 9 & 10 — ZERO white marshmallow pills!)
    if (u.flash_l.w > 0.04) {
        let fc = u.flash_l.xyz;
        let t_cl = dot(fc - ro, rd);
        if (t_cl > 0.15 && t_cl < hit_t + 1.2) {
            let dv = (ro + rd * t_cl) - fc;
            // Elongated forward blast plume along tank firing axis (+X) + crisp radial starburst spikes!
            let r_core = length(dv * vec3<f32>(0.48, 1.15, 1.05));
            if (r_core < 9.0) {
                let ang = atan2(dv.y, dv.z + dv.x * 0.35);
                let spikes = 0.65 + 0.55 * pow(abs(cos(ang * 3.0 + time * 6.0)), 4.0) + 0.35 * fbm2(dv.xy * 1.4 + vec2<f32>(time * 10.0, 0.0));
                let hot_core = exp(-r_core * r_core * 0.52) * spikes;
                let blast_halo = exp(-r_core * 0.52) * 0.45;
                col += (vec3<f32>(5.2, 3.6, 1.4) * hot_core + vec3<f32>(2.8, 0.78, 0.10) * blast_halo) * u.flash_l.w;
            }
        }
    }

    // 4. Shot 2 & Shot 4 Moving Volumetric Blizzard Veil Curtain (empty whiteout first 0.70s of Shot 4, then sweeps clear!)
    let veil = u.special.x;
    if (veil > 0.01 && hit_t > 22.0) {
        let uv_s = vec2<f32>(px / w, py / h);
        let gust = fbm2(vec2<f32>(uv_s.x * 3.8 + time * 1.65, uv_s.y * 5.2 + uv_s.x * 0.7));
        let edge_sweep = clamp((veil * 1.45 - uv_s.x * 0.38) + (gust - 0.5) * 0.42, 0.0, 1.0);
        let depth_gate = smoothstep(22.0, 52.0, hit_t);
        let veil_col = fog_col * (0.94 + 0.12 * gust);
        col = mix(col, veil_col, smoothstep(0.15, 0.82, edge_sweep) * depth_gate);
    }

    // 5. Fast Anisotropic Wind-Blown Snow Streaks (skipped on macro & calm establishing Shot 11)
    if (u.sun_dir.w > 0.25 && u.special.w > 1.5 && u.special.w < 10.5) {
        let uv_n = vec2<f32>(px / w, py / h);
        let streak1 = fbm2(vec2<f32>(uv_n.x * 16.0 + time * 14.0, uv_n.y * 55.0 + uv_n.x * 12.0));
        let flk1 = smoothstep(0.74, 0.88, streak1) * 0.20 * u.sun_dir.w;
        col = mix(col, vec3<f32>(0.90, 0.93, 0.96), flk1);
    }

    // 6. Shot 9 Close Blinding Orange Cannon Flash Wash on Left Half of Frame!
    if (u.special.w > 8.5 && u.special.w < 9.5 && u.flash_l.w > 0.15) {
        let left_wash = smoothstep(0.75, 0.05, px / w) * u.flash_l.w * 0.48;
        col += vec3<f32>(1.00, 0.50, 0.10) * left_wash;
    }

    return col;
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn lin_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.params.x;
    let h = u.params.y;
    let px = gid.x;
    let py = gid.y + u.params.w;
    if (px >= w || py >= h) { return; }

    let mode = u.counts.y;
    let spp = max(u.params.z, 1u);
    let aspect = f32(w) / f32(h);
    let tan_half = tan(u.cam_pos.w * 0.5);
    let focus_d = u.cam_fwd.w;
    let aperture = u.cam_right.w;

    let rgss = array<vec2<f32>, 4>(
        vec2<f32>(-0.125, -0.375),
        vec2<f32>( 0.375, -0.125),
        vec2<f32>(-0.375,  0.125),
        vec2<f32>( 0.125,  0.375)
    );

    var seed = pcg_u32(px * 1973u + py * 9277u + u.counts.z * 26699u + 733u);

    // Auxiliary Conditioning Modes (1=GreyBox, 2=Depth, 3=Normal, 4=SemanticMatte)
    if (mode != 0u) {
        let ndc_x = ((f32(px) + 0.5) / f32(w)) * 2.0 - 1.0;
        let ndc_y = 1.0 - ((f32(py) + 0.5) / f32(h)) * 2.0;
        let rd = normalize(u.cam_fwd.xyz + u.cam_right.xyz * (ndc_x * aspect * tan_half) + u.cam_up.xyz * (ndc_y * tan_half));
        let hit = trace_scene(u.cam_pos.xyz, rd, 950.0, mode == 1u);
        var out_c = vec3<f32>(0.0);
        if (mode == 1u) {
            if (hit.hit_kind == 0u) {
                out_c = eval_sky(rd);
            } else {
                let sun_d = normalize(u.sun_dir.xyz);
                let l = 0.52 + 0.14 * hit.n.y + 0.47 * max(0.0, dot(hit.n, sun_d));
                let fog_f = clamp(hit.t / (hit.t + 160.0), 0.0, 0.92);
                out_c = mix(hit.albedo * l + hit.emissive, u.sky_hor.xyz, fog_f * fog_f);
            }
            out_c = lin_to_srgb(clamp(out_c, vec3<f32>(0.0), vec3<f32>(1.0)));
        } else if (mode == 2u) {
            let k = select(1.0 / (1.0 + pow(hit.t / max(focus_d * 0.85, 6.0), 1.45)), 0.0, hit.hit_kind == 0u);
            out_c = vec3<f32>(k);
        } else if (mode == 3u) {
            out_c = select(hit.n * 0.5 + 0.5, vec3<f32>(0.5, 0.5, 1.0), hit.hit_kind == 0u);
        } else {
            out_c = select(matte_color(hit.group_id), vec3<f32>(0.0), hit.hit_kind == 0u);
        }
        let r8 = u32(clamp(out_c.x * 255.0 + 0.5, 0.0, 255.0));
        let g8 = u32(clamp(out_c.y * 255.0 + 0.5, 0.0, 255.0));
        let b8 = u32(clamp(out_c.z * 255.0 + 0.5, 0.0, 255.0));
        out_rgba[py * w + px] = r8 | (g8 << 8u) | (b8 << 16u) | (255u << 24u);
        return;
    }

    // MODE 0: PHOTOREALISTIC 4K ARCTIC CINEMA BEAUTY PASS!
    var accum = vec3<f32>(0.0);
    for (var s = 0u; s < spp; s += 1u) {
        let j = select(vec2<f32>(0.0), rgss[s & 3u], spp > 1u);
        let ndc_x = ((f32(px) + 0.5 + j.x) / f32(w)) * 2.0 - 1.0;
        let ndc_y = 1.0 - ((f32(py) + 0.5 + j.y) / f32(h)) * 2.0;
        let pin_dir = normalize(u.cam_fwd.xyz + u.cam_right.xyz * (ndc_x * aspect * tan_half) + u.cam_up.xyz * (ndc_y * tan_half));

        var ro = u.cam_pos.xyz;
        var rd = pin_dir;
        if (aperture > 0.0005 && spp > 1u) {
            let rl = sqrt(rand01(&seed)) * aperture;
            let al = 2.0 * PI * rand01(&seed);
            let loff = u.cam_right.xyz * (cos(al) * rl) + u.cam_up.xyz * (sin(al) * rl);
            let fpt = u.cam_pos.xyz + pin_dir * focus_d;
            ro = u.cam_pos.xyz + loff;
            rd = normalize(fpt - ro);
        }

        var col = vec3<f32>(0.0);
        var throughput = vec3<f32>(1.0);
        var prim_t = 950.0;
        for (var b = 0u; b < 2u; b += 1u) {
            let hit = trace_scene(ro, rd, 950.0, false);
            if (b == 0u) { prim_t = hit.t; }
            if (hit.hit_kind == 0u) {
                col += throughput * eval_sky(rd);
                break;
            }
            let p = ro + rd * hit.t;
            let v = -rd;
            col += throughput * shade_arctic(hit, p, v, b == 0u);
            if (b == 0u && hit.rough < 0.22 && (hit.hit_kind == 1u || hit.mat_id == 8u)) {
                let ndv = max(dot(hit.n, v), 0.0);
                let fres = 0.05 + 0.95 * pow(1.0 - ndv, 4.0);
                let bounce_g = select(0.85, 0.09, hit.mat_id == 8u);
                throughput *= fres * clamp((0.24 - hit.rough) / 0.22, 0.0, bounce_g);
                ro = p + hit.n * 0.02;
                rd = reflect(rd, hit.n);
            } else {
                break;
            }
        }

        col = apply_blizzard_atmosphere(col, u.cam_pos.xyz, pin_dir, prim_t, f32(px), f32(py), f32(w), f32(h));
        accum += col;
    }

    accum /= f32(spp);
    accum *= pow(2.0, u.sky_zen.w);

    // Nordic Arctic Cinema Grade (deep spruce-slate shadow punch, gentle corner falloff, fine film grain)
    let uv_c = vec2<f32>(f32(px) / f32(w) - 0.5, f32(py) / f32(h) - 0.5);
    let vig = 1.0 - dot(uv_c, uv_c) * 0.38;
    let grain = (rand01(&seed) - 0.5) * 0.012;
    var mapped = aces_tonemap(accum * vig);
    // Slight contrast S-curve + crisp Nordic saturation preserving crimson iris & orange fire!
    mapped = clamp((mapped - vec3<f32>(0.015)) * 1.045, vec3<f32>(0.0), vec3<f32>(1.0));
    let luma = dot(mapped, vec3<f32>(0.299, 0.587, 0.114));
    mapped = mix(vec3<f32>(luma), mapped, 0.92);
    mapped = lin_to_srgb(clamp(mapped + vec3<f32>(grain), vec3<f32>(0.0), vec3<f32>(1.0)));

    let r8 = u32(clamp(mapped.x * 255.0 + 0.5, 0.0, 255.0));
    let g8 = u32(clamp(mapped.y * 255.0 + 0.5, 0.0, 255.0));
    let b8 = u32(clamp(mapped.z * 255.0 + 0.5, 0.0, 255.0));
    out_rgba[py * w + px] = r8 | (g8 << 8u) | (b8 << 16u) | (255u << 24u);
}
"#;

pub struct GpuInfoMeta {
    pub name: String,
    pub vendor: u32,
    pub device_id: u32,
    pub backend: String,
    pub is_radeon_8060s: bool,
}

pub struct WhiteoutGpuRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    pub meta: GpuInfoMeta,
    u_buf: wgpu::Buffer,
    val_buf: wgpu::Buffer,
    ar_buf: wgpu::Buffer,
    na_buf: wgpu::Buffer,
    cap_buf: wgpu::Buffer,
    grp_buf: wgpu::Buffer,
    obb_buf: wgpu::Buffer,
    max_caps: usize,
    max_groups: usize,
    max_obbs: usize,
}

impl WhiteoutGpuRenderer {
    pub fn new(assets: &ArcticPcgAssets) -> Self {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::DX12 | wgpu::Backends::VULKAN,
            ..Default::default()
        });

        // STRICT HARDWARE ISOLATION: Pin explicitly to AMD Radeon 8060S (NEVER RTX 4090!)
        let mut chosen = instance
            .enumerate_adapters(wgpu::Backends::DX12)
            .into_iter()
            .find(|a| a.get_info().name.to_ascii_lowercase().contains("8060s"));
        if chosen.is_none() {
            chosen = instance
                .enumerate_adapters(wgpu::Backends::VULKAN)
                .into_iter()
                .find(|a| a.get_info().name.to_ascii_lowercase().contains("8060s"));
        }
        let chosen = chosen.expect("CRITICAL: AMD Radeon 8060S not found! Refusing to touch busy RTX 4090.");
        let info = chosen.get_info();
        assert!(!info.name.to_ascii_lowercase().contains("4090"), "ABORT: Must not touch RTX 4090!");

        let meta = GpuInfoMeta {
            name: info.name.clone(),
            vendor: info.vendor,
            device_id: info.device,
            backend: format!("{:?}", info.backend),
            is_radeon_8060s: info.name.to_ascii_lowercase().contains("8060s"),
        };

        let limits = wgpu::Limits {
            max_storage_buffer_binding_size: 256 * 1024 * 1024,
            max_buffer_size: 256 * 1024 * 1024,
            max_storage_buffers_per_shader_stage: 8,
            ..Default::default()
        };

        let (device, queue) = pollster::block_on(chosen.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("whiteout_8060s_device"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .expect("Failed to open Radeon 8060S device");

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("whiteout_wgsl"),
            source: wgpu::ShaderSource::Wgsl(WGSL_WHITEOUT.into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("whiteout_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 3, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 4, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 5, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 6, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 7, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            ],
        });

        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("whiteout_pl"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("whiteout_pipeline"),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let u_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("u_buf"),
            size: std::mem::size_of::<CinemaUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let val_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("val_buf"),
            contents: bytemuck::cast_slice(&assets.valley_h),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let ar_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ar_buf"),
            contents: bytemuck::cast_slice(&assets.albedo_rough),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let na_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("na_buf"),
            contents: bytemuck::cast_slice(&assets.normal_ao),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let max_caps = 512usize;
        let max_groups = 32usize;
        let max_obbs = 256usize;
        let cap_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cap_buf"),
            size: (max_caps * std::mem::size_of::<CapsuleGpu>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let grp_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("grp_buf"),
            size: (max_groups * std::mem::size_of::<ActorGroupGpu>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let obb_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("obb_buf"),
            size: (max_obbs * std::mem::size_of::<ObbGpu>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self { device, queue, pipeline, bgl, meta, u_buf, val_buf, ar_buf, na_buf, cap_buf, grp_buf, obb_buf, max_caps, max_groups, max_obbs }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_frame(
        &self,
        width: u32,
        height: u32,
        spp: u32,
        tile_rows: u32,
        render_mode: u32,
        cam: &CameraEval,
        spec: &FilmSpec,
        st: &FrameWorldState,
    ) -> (Vec<u8>, f64) {
        let t0 = Instant::now();
        let n_caps = st.capsules.len().min(self.max_caps);
        let n_grps = st.groups.len().min(self.max_groups);
        let n_obbs = st.obbs.len().min(self.max_obbs);
        if n_caps > 0 {
            self.queue.write_buffer(&self.cap_buf, 0, bytemuck::cast_slice(&st.capsules[..n_caps]));
        }
        if n_grps > 0 {
            self.queue.write_buffer(&self.grp_buf, 0, bytemuck::cast_slice(&st.groups[..n_grps]));
        }
        if n_obbs > 0 {
            self.queue.write_buffer(&self.obb_buf, 0, bytemuck::cast_slice(&st.obbs[..n_obbs]));
        }

        let byte_len = (width as u64) * (height as u64) * 4;
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("out_rgba"),
            size: byte_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let read_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("read_rgba"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.val_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.ar_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.na_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: self.cap_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: self.grp_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: self.obb_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: out_buf.as_entire_binding() },
            ],
        });

        // Right-handed camera basis with exact Dutch roll support!
        let cp = cam.pos;
        let lk = cam.look;
        let d = [lk[0] - cp[0], lk[1] - cp[1], lk[2] - cp[2]];
        let focus_d = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(0.5);
        let fwd = [d[0] / focus_d, d[1] / focus_d, d[2] / focus_d];
        let wup = [0.0_f32, 1.0, 0.0];
        let rx0 = fwd[1] * wup[2] - fwd[2] * wup[1];
        let ry0 = fwd[2] * wup[0] - fwd[0] * wup[2];
        let rz0 = fwd[0] * wup[1] - fwd[1] * wup[0];
        let rl = (rx0 * rx0 + ry0 * ry0 + rz0 * rz0).sqrt().max(1e-6);
        let r0 = [rx0 / rl, ry0 / rl, rz0 / rl];
        let u0 = [
            r0[1] * fwd[2] - r0[2] * fwd[1],
            r0[2] * fwd[0] - r0[0] * fwd[2],
            r0[0] * fwd[1] - r0[1] * fwd[0],
        ];
        let cr = cam.roll_rad.cos();
        let sr = cam.roll_rad.sin();
        let right = [r0[0] * cr + u0[0] * sr, r0[1] * cr + u0[1] * sr, r0[2] * cr + u0[2] * sr];
        let up = [u0[0] * cr - r0[0] * sr, u0[1] * cr - r0[1] * sr, u0[2] * cr - r0[2] * sr];

        let show_eye = u32::from(st.shot_id >= 4);
        let mut y_off = 0u32;
        while y_off < height {
            let rows = tile_rows.min(height - y_off);
            let uni = CinemaUniforms {
                cam_pos: [cp[0], cp[1], cp[2], cam.fov_y_rad],
                cam_fwd: [fwd[0], fwd[1], fwd[2], focus_d],
                cam_right: [right[0], right[1], right[2], cam.aperture],
                cam_up: [up[0], up[1], up[2], st.time_s],
                sky_zen: [spec.sky_zenith[0], spec.sky_zenith[1], spec.sky_zenith[2], spec.exposure],
                sky_hor: [spec.sky_horizon[0], spec.sky_horizon[1], spec.sky_horizon[2], cam.fog],
                sun_dir: [spec.cloud_break_dir[0], spec.cloud_break_dir[1], spec.cloud_break_dir[2], st.wind_strength],
                eye_pos: [st.eye_center[0], st.eye_center[1], st.eye_center[2], st.eye_radius],
                eye_gaze: [st.eye_gaze[0], st.eye_gaze[1], st.eye_gaze[2], st.lid_open],
                fire_l: [st.fire_pos[0], st.fire_pos[1], st.fire_pos[2], st.fire_intensity],
                flash_l: [st.flash_pos[0], st.flash_pos[1], st.flash_pos[2], st.flash_intensity],
                special: [st.snow_veil, st.jet_reflect_x, st.head_yaw_rad, st.shot_id as f32],
                params: [width, height, spp, y_off],
                counts: [n_grps as u32, render_mode, st.frame, show_eye],
                extra: [n_obbs as u32, 0, 0, 0],
            };
            self.queue.write_buffer(&self.u_buf, 0, bytemuck::bytes_of(&uni));

            let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("enc") });
            {
                let mut cp_pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("pass"), timestamp_writes: None });
                cp_pass.set_pipeline(&self.pipeline);
                cp_pass.set_bind_group(0, &bg, &[]);
                cp_pass.dispatch_workgroups(width.div_ceil(8), rows.div_ceil(8), 1);
            }
            if y_off + rows >= height {
                enc.copy_buffer_to_buffer(&out_buf, 0, &read_buf, 0, byte_len);
            }
            self.queue.submit(Some(enc.finish()));
            self.device.poll(wgpu::Maintain::Wait);
            y_off += rows;
        }

        let slice = read_buf.slice(..);
        let (tx, rx_m) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        self.device.poll(wgpu::Maintain::Wait);
        rx_m.recv().unwrap().expect("GPU readback failed");
        let rgba = slice.get_mapped_range().to_vec();
        read_buf.unmap();
        (rgba, t0.elapsed().as_secs_f64() * 1000.0)
    }
}
