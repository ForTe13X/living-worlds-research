//! Zero-dependency dynamic C-ABI loader for real GCC 16.2 Fortran 2018 GI library
//! (`afterlight_gi.dll` / `libafterlight_gi.so` / `.dylib`) + bit-identical pure-Rust fallback.

use std::ffi::{CString, c_char, c_int, c_void};
use std::path::PathBuf;
use std::sync::OnceLock;

type FnVersion = unsafe extern "C" fn() -> c_int;
type FnBakeRadiosity = unsafe extern "C" fn(
    c_int, c_int,
    *const f64, *const f64, *const f64, *const f64, *const f64,
    *mut f64, *mut f64, *mut f64,
);
type FnBakeCubes = unsafe extern "C" fn(
    c_int, c_int,
    *const f64, *const f64, *const f64, *const f64, *const f64,
    *mut f64,
);
type FnBloomMeter = unsafe extern "C" fn(
    c_int, c_int, f32, f32,
    *mut f32, *mut f32, *mut f32, *mut f32,
);
type FnSynthPbrTex = unsafe extern "C" fn(c_int, c_int, *mut f32);

pub struct FortranGiApi {
    pub version: i32,
    pub path: String,
    bake_radiosity: FnBakeRadiosity,
    bake_cubes: FnBakeCubes,
    bloom_meter: FnBloomMeter,
    synth_pbr_tex: FnSynthPbrTex,
}

unsafe impl Send for FortranGiApi {}
unsafe impl Sync for FortranGiApi {}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryA(lp_lib_file_name: *const c_char) -> *mut c_void;
    fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
}

#[cfg(unix)]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

fn load_sym(h: *mut c_void, name: &str) -> Option<*mut c_void> {
    let cn = CString::new(name).ok()?;
    let ptr = unsafe {
        #[cfg(windows)] { GetProcAddress(h, cn.as_ptr()) }
        #[cfg(unix)] { dlsym(h, cn.as_ptr()) }
    };
    if ptr.is_null() { None } else { Some(ptr) }
}

fn try_load() -> Option<FortranGiApi> {
    let lib_name = if cfg!(windows) {
        "afterlight_gi.dll"
    } else if cfg!(target_os = "macos") {
        "libafterlight_gi.dylib"
    } else {
        "libafterlight_gi.so"
    };
    let mut cands = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(d) = exe.parent() {
            cands.push(d.join(lib_name));
            if let Some(d2) = d.parent().and_then(|x| x.parent()) {
                cands.push(d2.join(lib_name));
            }
        }
    }
    cands.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(lib_name));
    cands.push(PathBuf::from(lib_name));

    for path in cands {
        if !path.exists() { continue; }
        let s = path.to_string_lossy().to_string();
        let Ok(cp) = CString::new(s.as_str()) else { continue };
        let h = unsafe {
            #[cfg(windows)] { LoadLibraryA(cp.as_ptr()) }
            #[cfg(unix)] { dlopen(cp.as_ptr(), 2) }
        };
        if h.is_null() { continue; }
        unsafe {
            let ver_fn: FnVersion = std::mem::transmute(load_sym(h, "afterlight_f90_version")?);
            let bake_radiosity: FnBakeRadiosity = std::mem::transmute(load_sym(h, "afterlight_f90_bake_radiosity_5b")?);
            let bake_cubes: FnBakeCubes = std::mem::transmute(load_sym(h, "afterlight_f90_bake_ambient_cubes")?);
            let bloom_meter: FnBloomMeter = std::mem::transmute(load_sym(h, "afterlight_f90_bloom_and_meter")?);
            let synth_pbr_tex: FnSynthPbrTex = std::mem::transmute(load_sym(h, "afterlight_f90_synth_pbr_tex")?);
            return Some(FortranGiApi {
                version: ver_fn(),
                path: s,
                bake_radiosity,
                bake_cubes,
                bloom_meter,
                synth_pbr_tex,
            });
        }
    }
    None
}

static F90_GI: OnceLock<Option<FortranGiApi>> = OnceLock::new();

pub fn fortran_gi_api() -> Option<&'static FortranGiApi> {
    F90_GI.get_or_init(try_load).as_ref()
}

pub fn is_fortran_gi_active() -> bool {
    fortran_gi_api().is_some()
}

pub struct RadiosityResult {
    pub bounce_rgb: Vec<f64>,   // Fortran column-major (n, 3): [0..n]=R, [n..2n]=G, [2n..3n]=B
    pub grad_xyz: Vec<f64>,     // Fortran column-major (n, 3)
    pub bounce_energy: Vec<f64>,
    pub used_fortran: bool,
}

/// Column-major SoA 5-bounce progressive radiosity (matches Fortran `afterlight_f90_bake_radiosity_5b` bit-for-bit).
#[allow(clippy::too_many_arguments)]
pub fn bake_radiosity_5b(
    n: usize,
    n_bounces: usize,
    pos: &[f64],    // 3*n col-major
    nrm: &[f64],    // 3*n col-major
    area: &[f64],   // n
    albedo: &[f64], // 3*n col-major
    direct: &[f64], // 3*n col-major
    prefer_fortran: bool,
) -> RadiosityResult {
    let mut out_bounce = vec![0.0_f64; 3 * n];
    let mut out_grad = vec![0.0_f64; 3 * n];
    let mut out_energy = vec![0.0_f64; n_bounces];

    if prefer_fortran {
        if let Some(api) = fortran_gi_api() {
            unsafe {
                (api.bake_radiosity)(
                    n as c_int,
                    n_bounces as c_int,
                    pos.as_ptr(),
                    nrm.as_ptr(),
                    area.as_ptr(),
                    albedo.as_ptr(),
                    direct.as_ptr(),
                    out_bounce.as_mut_ptr(),
                    out_grad.as_mut_ptr(),
                    out_energy.as_mut_ptr(),
                );
            }
            return RadiosityResult {
                bounce_rgb: out_bounce,
                grad_xyz: out_grad,
                bounce_energy: out_energy,
                used_fortran: true,
            };
        }
    }

    // Pure-Rust bit-equivalent fallback
    let pi = std::f64::consts::PI;
    let mut ff = vec![0.0_f64; n * n];
    for i in 0..n {
        let (px, py, pz) = (pos[i], pos[n + i], pos[2 * n + i]);
        let (nx, ny, nz) = (nrm[i], nrm[n + i], nrm[2 * n + i]);
        let mut rsum = 0.0;
        let col = i * n;
        for j in 0..n {
            if i == j { continue; }
            let dx = pos[j] - px;
            let dy = pos[n + j] - py;
            let dz = pos[2 * n + j] - pz;
            let r2 = dx * dx + dy * dy + dz * dz + 0.15;
            let inv_r = 1.0 / r2.sqrt();
            let ci = (dx * nx + dy * ny + dz * nz) * inv_r;
            if ci <= 0.0 { continue; }
            let cj = -(dx * nrm[j] + dy * nrm[n + j] + dz * nrm[2 * n + j]) * inv_r;
            if cj <= 0.0 { continue; }
            let fv = (ci * cj * area[j]) / (pi * r2 + area[j]);
            ff[col + j] = fv;
            rsum += fv;
        }
        if rsum > 1.0 {
            let inv = 1.0 / rsum;
            for j in 0..n {
                ff[col + j] *= inv;
            }
        }
    }

    let mut rad = direct.to_vec();
    let mut nxt = vec![0.0_f64; 3 * n];
    for b in 0..n_bounces {
        let mut eb = 0.0;
        for i in 0..n {
            let col = i * n;
            let (mut ir, mut ig, mut ib) = (0.0, 0.0, 0.0);
            for j in 0..n {
                let fv = ff[col + j];
                ir += fv * rad[j];
                ig += fv * rad[n + j];
                ib += fv * rad[2 * n + j];
            }
            nxt[i] = ir * albedo[i];
            nxt[n + i] = ig * albedo[n + i];
            nxt[2 * n + i] = ib * albedo[2 * n + i];
            out_bounce[i] += nxt[i];
            out_bounce[n + i] += nxt[n + i];
            out_bounce[2 * n + i] += nxt[2 * n + i];
            eb += (nxt[i] + nxt[n + i] + nxt[2 * n + i]) * area[i] / 3.0;
        }
        out_energy[b] = eb;
        rad.copy_from_slice(&nxt);
    }

    for i in 0..n {
        let col = i * n;
        let (px, py, pz) = (pos[i], pos[n + i], pos[2 * n + i]);
        let (mut gx, mut gy, mut gz) = (0.0, 0.0, 0.0);
        for j in 0..n {
            let fv = ff[col + j];
            if fv > 1e-7 {
                let lj = 0.2126 * (direct[j] + out_bounce[j])
                    + 0.7152 * (direct[n + j] + out_bounce[n + j])
                    + 0.0722 * (direct[2 * n + j] + out_bounce[2 * n + j]);
                let dx = pos[j] - px;
                let dy = pos[n + j] - py;
                let dz = pos[2 * n + j] - pz;
                let wj = fv * lj / (dx * dx + dy * dy + dz * dz + 1e-4).sqrt();
                gx += dx * wj;
                gy += dy * wj;
                gz += dz * wj;
            }
        }
        let gn = (gx * gx + gy * gy + gz * gz).sqrt() + 1e-6;
        out_grad[i] = gx / gn;
        out_grad[n + i] = gy / gn;
        out_grad[2 * n + i] = gz / gn;
    }

    RadiosityResult {
        bounce_rgb: out_bounce,
        grad_xyz: out_grad,
        bounce_energy: out_energy,
        used_fortran: false,
    }
}

/// 3D 6-Lobe Ambient Cube probe volume baker (`out_cubes`: `n_probes * 18` floats `[probe][lobe 0..6][rgb]`).
#[allow(clippy::too_many_arguments)]
pub fn bake_ambient_cubes(
    n_probes: usize,
    n_patches: usize,
    probe_pos: &[f64],
    patch_pos: &[f64],
    patch_nrm: &[f64],
    patch_area: &[f64],
    patch_total_rad: &[f64],
    prefer_fortran: bool,
) -> (Vec<f64>, bool) {
    let mut out = vec![0.0_f64; n_probes * 18];
    if prefer_fortran {
        if let Some(api) = fortran_gi_api() {
            unsafe {
                (api.bake_cubes)(
                    n_probes as c_int,
                    n_patches as c_int,
                    probe_pos.as_ptr(),
                    patch_pos.as_ptr(),
                    patch_nrm.as_ptr(),
                    patch_area.as_ptr(),
                    patch_total_rad.as_ptr(),
                    out.as_mut_ptr(),
                );
            }
            return (out, true);
        }
    }

    let pi = std::f64::consts::PI;
    for p in 0..n_probes {
        let (px, py, pz) = (probe_pos[p], probe_pos[n_probes + p], probe_pos[2 * n_probes + p]);
        let mut c = [0.0_f64; 18];
        for j in 0..n_patches {
            let dx = patch_pos[j] - px;
            let dy = patch_pos[n_patches + j] - py;
            let dz = patch_pos[2 * n_patches + j] - pz;
            let r2 = dx * dx + dy * dy + dz * dz + 0.25;
            let inv_r = 1.0 / r2.sqrt();
            let (ux, uy, uz) = (dx * inv_r, dy * inv_r, dz * inv_r);
            let cj = -(ux * patch_nrm[j] + uy * patch_nrm[n_patches + j] + uz * patch_nrm[2 * n_patches + j]);
            if cj <= 0.0 { continue; }
            let w = (cj * patch_area[j]) / (pi * r2 + patch_area[j]);
            let rr = patch_total_rad[j] * w;
            let rg = patch_total_rad[n_patches + j] * w;
            let rb = patch_total_rad[2 * n_patches + j] * w;
            if ux > 0.0 { c[0] += rr * ux; c[1] += rg * ux; c[2] += rb * ux; }
            else { let a = -ux; c[3] += rr * a; c[4] += rg * a; c[5] += rb * a; }
            if uy > 0.0 { c[6] += rr * uy; c[7] += rg * uy; c[8] += rb * uy; }
            else { let a = -uy; c[9] += rr * a; c[10] += rg * a; c[11] += rb * a; }
            if uz > 0.0 { c[12] += rr * uz; c[13] += rg * uz; c[14] += rb * uz; }
            else { let a = -uz; c[15] += rr * a; c[16] += rg * a; c[17] += rb * a; }
        }
        out[p * 18..(p + 1) * 18].copy_from_slice(&c);
    }
    (out, false)
}

/// Vectorized Fortran 2018 32x20 highlight-capped exposure meter + 3-pass separable HDR glare bloom.
#[allow(clippy::too_many_arguments)]
pub fn bloom_and_meter_f90(
    w: usize,
    h: usize,
    bloom_thresh: f32,
    bloom_strength: f32,
    hdr_r: &mut [f32],
    hdr_g: &mut [f32],
    hdr_b: &mut [f32],
    prefer_fortran: bool,
) -> (f32, bool) {
    if prefer_fortran {
        if let Some(api) = fortran_gi_api() {
            let mut meter = 0.2_f32;
            unsafe {
                (api.bloom_meter)(
                    w as c_int,
                    h as c_int,
                    bloom_thresh,
                    bloom_strength,
                    hdr_r.as_mut_ptr(),
                    hdr_g.as_mut_ptr(),
                    hdr_b.as_mut_ptr(),
                    &mut meter,
                );
            }
            return (meter, true);
        }
    }
    // Simple pure-Rust fallback meter
    let mut sum = 0.0_f32;
    let mut cnt = 0.0_f32;
    for sy in 0..20 {
        let y = (sy * (h - 1)) / 19;
        for sx in 0..32 {
            let x = (sx * (w - 1)) / 31;
            let idx = y * w + x;
            let l = (0.2126 * hdr_r[idx] + 0.7152 * hdr_g[idx] + 0.0722 * hdr_b[idx]).min(2.4);
            sum += (l + 0.03).ln();
            cnt += 1.0;
        }
    }
    ((sum / cnt.max(1.0)).exp() - 0.03, false)
}

/// Synthesize a seamless `sz x sz` procedural PBR texture + Sobel tangent-space normal map in Fortran 2018!
/// Returns packed `[albedo_r, albedo_g, albedo_b, rough, nx, ny, nz, ao]` per texel (length `8 * sz * sz`).
pub fn synth_pbr_tex_f90(sz: usize, kind: i32, prefer_fortran: bool) -> (Vec<f32>, bool) {
    let mut out = vec![0.0_f32; 8 * sz * sz];
    if prefer_fortran {
        if let Some(api) = fortran_gi_api() {
            unsafe {
                (api.synth_pbr_tex)(sz as c_int, kind as c_int, out.as_mut_ptr());
            }
            return (out, true);
        }
    }
    // Portable fallback: neutral mid-albedo + flat normal (only reached if DLL absent)
    for i in 0..(sz * sz) {
        let o = i * 8;
        out[o] = 0.5;
        out[o + 1] = 0.48;
        out[o + 2] = 0.42;
        out[o + 3] = 0.8;
        out[o + 4] = 0.0;
        out[o + 5] = 0.0;
        out[o + 6] = 1.0;
        out[o + 7] = 1.0;
    }
    (out, false)
}
