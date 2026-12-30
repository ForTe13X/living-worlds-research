//! Zero-Dependency C-ABI Loader & Parity Verifier for BOTH Native Polyglot Libraries:
//!   1. `whiteout_pcg.dll` (GCC 16.2 Fortran 2018 Arctic Valley Heightfield + 6x512^2 PBR/Sobel/Cyclops-Iris)
//!   2. `whiteout_avx2.dll` (Real Hand-Written x86-64 AVX2 256-bit RGBA8->RGB24 Frame Compactor!)

use std::ffi::{CString, c_char, c_int, c_void};
use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::Instant;

type FnVer = unsafe extern "C" fn() -> c_int;
type FnBuildValley = unsafe extern "C" fn(c_int, *mut f32);
type FnSynthPbr = unsafe extern "C" fn(c_int, c_int, *mut f32, *mut f32);
type FnAvx2Pack = unsafe extern "C" fn(*const u8, *mut u8, u64);

pub struct NativePolyglotApi {
    pub fortran_version: i32,
    pub avx2_version: i32,
    build_valley: FnBuildValley,
    synth_pbr: FnSynthPbr,
    avx2_pack: FnAvx2Pack,
}

unsafe impl Send for NativePolyglotApi {}
unsafe impl Sync for NativePolyglotApi {}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryA(lp: *const c_char) -> *mut c_void;
    fn GetProcAddress(h: *mut c_void, sym: *const c_char) -> *mut c_void;
}

fn load_dll(lib: &str) -> Option<*mut c_void> {
    let mut cands = Vec::new();
    if let Ok(exe) = std::env::current_exe()
        && let Some(d) = exe.parent() {
            cands.push(d.join(lib));
            if let Some(d2) = d.parent().and_then(|x| x.parent()) {
                cands.push(d2.join(lib));
            }
        }
    cands.push(PathBuf::from(env!("OUT_DIR")).join(lib));
    cands.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(lib));
    cands.push(PathBuf::from(lib));
    for p in cands {
        if !p.exists() { continue; }
        let Ok(cp) = CString::new(p.to_string_lossy().as_ref()) else { continue };
        let h = unsafe { LoadLibraryA(cp.as_ptr()) };
        if !h.is_null() { return Some(h); }
    }
    None
}

fn load_sym(h: *mut c_void, name: &str) -> Option<*mut c_void> {
    let cn = CString::new(name).ok()?;
    let ptr = unsafe { GetProcAddress(h, cn.as_ptr()) };
    if ptr.is_null() { None } else { Some(ptr) }
}

static API: OnceLock<NativePolyglotApi> = OnceLock::new();

pub fn native_api() -> &'static NativePolyglotApi {
    API.get_or_init(|| {
        let hf = load_dll("whiteout_pcg.dll").expect("Failed to load Fortran whiteout_pcg.dll");
        let ha = load_dll("whiteout_avx2.dll").expect("Failed to load x86-64 AVX2 whiteout_avx2.dll");
        unsafe {
            let fver: FnVer = std::mem::transmute(load_sym(hf, "whiteout_f90_version").expect("whiteout_f90_version"));
            let build_valley: FnBuildValley = std::mem::transmute(load_sym(hf, "whiteout_f90_build_valley").expect("whiteout_f90_build_valley"));
            let synth_pbr: FnSynthPbr = std::mem::transmute(load_sym(hf, "whiteout_f90_synth_pbr_tex").expect("whiteout_f90_synth_pbr_tex"));
            let aver: FnVer = std::mem::transmute(load_sym(ha, "whiteout_avx2_version").expect("whiteout_avx2_version"));
            let avx2_pack: FnAvx2Pack = std::mem::transmute(load_sym(ha, "whiteout_avx2_rgba_to_rgb24").expect("whiteout_avx2_rgba_to_rgb24"));
            NativePolyglotApi {
                fortran_version: fver(),
                avx2_version: aver(),
                build_valley,
                synth_pbr,
                avx2_pack,
            }
        }
    })
}

pub struct ArcticPcgAssets {
    pub valley_n: usize,
    pub valley_h: Vec<f32>,
    pub valley_ms: f64,
    pub tex_size: usize,
    pub num_kinds: usize,
    pub albedo_rough: Vec<[f32; 4]>,
    pub normal_ao: Vec<[f32; 4]>,
    pub pbr_ms: f64,
}

/// Synthesizes the 256x256 glacial valley heightfield + 6x512x512 seamless Arctic/Cyclops-Iris PBR/Sobel atlases in native Fortran 2018!
pub fn build_arctic_pcg_f90() -> ArcticPcgAssets {
    let api = native_api();
    let valley_n = 256usize;
    let mut valley_h = vec![0.0_f32; valley_n * valley_n];
    let t0 = Instant::now();
    unsafe { (api.build_valley)(valley_n as c_int, valley_h.as_mut_ptr()); }
    let valley_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let sz = 512usize;
    let kinds = 6usize;
    let per_tex = sz * sz * 4;
    let mut ar_parts: Vec<Vec<f32>> = (0..kinds).map(|_| vec![0.0_f32; per_tex]).collect();
    let mut na_parts: Vec<Vec<f32>> = (0..kinds).map(|_| vec![0.0_f32; per_tex]).collect();

    let t1 = Instant::now();
    std::thread::scope(|s| {
        for (k, (ar, na)) in ar_parts.iter_mut().zip(na_parts.iter_mut()).enumerate() {
            s.spawn(move || unsafe {
                (api.synth_pbr)(sz as c_int, k as c_int, ar.as_mut_ptr(), na.as_mut_ptr());
            });
        }
    });
    let pbr_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let mut albedo_rough = Vec::with_capacity(kinds * sz * sz);
    let mut normal_ao = Vec::with_capacity(kinds * sz * sz);
    for (ar, na) in ar_parts.into_iter().zip(na_parts) {
        for c in ar.chunks_exact(4) { albedo_rough.push([c[0], c[1], c[2], c[3]]); }
        for c in na.chunks_exact(4) { normal_ao.push([c[0], c[1], c[2], c[3]]); }
    }
    ArcticPcgAssets { valley_n, valley_h, valley_ms, tex_size: sz, num_kinds: kinds, albedo_rough, normal_ao, pbr_ms }
}

/// Real x86-64 AVX2 RGBA8 -> RGB24 fast frame compaction!
#[inline]
pub fn pack_rgba_to_rgb24_avx2(rgba: &[u8], rgb_out: &mut [u8]) {
    let n_pix = rgba.len() / 4;
    assert!(rgb_out.len() >= n_pix * 3);
    unsafe { (native_api().avx2_pack)(rgba.as_ptr(), rgb_out.as_mut_ptr(), n_pix as u64); }
}

pub struct Avx2BenchResult {
    pub avx2_version: i32,
    pub bit_exact_mismatches: usize,
    pub avx2_ms_per_1080p: f64,
    pub scalar_ms_per_1080p: f64,
    pub avx2_gbps: f64,
    pub speedup_vs_scalar: f64,
}

/// Benchmarks our hand-written x86-64 AVX2 256-bit RGBA->RGB24 kernel vs scalar Rust (100% bit-exactness checked!).
pub fn bench_and_verify_avx2_pack() -> Avx2BenchResult {
    let api = native_api();
    let n_pix = 1920usize * 1080usize;
    let mut src = vec![0u8; n_pix * 4];
    for (i, b) in src.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(37) ^ (i >> 3)) & 255) as u8;
    }
    let mut out_avx = vec![0u8; n_pix * 3];
    let mut out_sca = vec![0u8; n_pix * 3];

    // Bit-exactness verification against scalar reference
    pack_rgba_to_rgb24_avx2(&src, &mut out_avx);
    for i in 0..n_pix {
        out_sca[i * 3] = src[i * 4];
        out_sca[i * 3 + 1] = src[i * 4 + 1];
        out_sca[i * 3 + 2] = src[i * 4 + 2];
    }
    let mismatches = out_avx.iter().zip(out_sca.iter()).filter(|(a, b)| a != b).count();
    assert_eq!(mismatches, 0, "x86-64 AVX2 RGBA->RGB24 parity mismatch!");

    let iters = 40usize;
    let t0 = Instant::now();
    for _ in 0..iters {
        pack_rgba_to_rgb24_avx2(&src, &mut out_avx);
        std::hint::black_box(&out_avx);
    }
    let avx2_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    let t1 = Instant::now();
    for _ in 0..iters {
        for (dst, px) in out_sca.chunks_exact_mut(3).zip(src.chunks_exact(4)) {
            dst[0] = px[0];
            dst[1] = px[1];
            dst[2] = px[2];
        }
        std::hint::black_box(&out_sca);
    }
    let scalar_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    let bytes_moved = (n_pix * 7) as f64; // 4B read + 3B write per pixel
    let avx2_gbps = (bytes_moved / 1e9) / (avx2_ms / 1000.0);
    Avx2BenchResult {
        avx2_version: api.avx2_version,
        bit_exact_mismatches: mismatches,
        avx2_ms_per_1080p: avx2_ms,
        scalar_ms_per_1080p: scalar_ms,
        avx2_gbps,
        speedup_vs_scalar: scalar_ms / avx2_ms.max(1e-6),
    }
}
