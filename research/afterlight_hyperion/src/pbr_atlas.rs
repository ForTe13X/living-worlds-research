//! AFTERLIGHT-HYPERION v2.0 — High-Frequency Seamless Procedural PBR Texture Atlas
//! Synthesized at startup in native GCC 16.2 Fortran 2018 (`afterlight_f90_synth_pbr_tex`,
//! 6 x 512x512 = 1.57M texels of 7-octave Ridged-fBm + Voronoi cracks + beveled tiles +
//! Sobel tangent-space normal maps, zero external `.webp` files!).

use crate::fortran_ffi::synth_pbr_tex_f90;
use crate::scene::Vec3;
use std::time::Instant;

pub const PBR_TEX_SIZE: usize = 512;
pub const PBR_KIND_CONCRETE: usize = 0;
pub const PBR_KIND_POOL_TILE: usize = 1;
pub const PBR_KIND_RUST_STEEL: usize = 2;
pub const PBR_KIND_WOOD: usize = 3;
pub const PBR_KIND_CANVAS: usize = 4;
pub const PBR_KIND_VAULT: usize = 5;
pub const PBR_NUM_KINDS: usize = 6;

#[derive(Clone, Copy)]
pub struct PbrTexel {
    pub albedo: Vec3,
    pub rough: f32,
    pub tangent_n: Vec3, // (nx, ny, nz) in tangent space
    pub ao: f32,
}

pub struct PbrAtlasBank {
    pub size: usize,
    pub maps: Vec<Vec<f32>>, // 6 maps, each 8 * size * size
    pub synth_ms: f64,
    pub used_fortran: bool,
}

impl PbrAtlasBank {
    /// Synthesize all 6 seamless `512x512` PBR texture sets concurrently via re-entrant Fortran 2018!
    pub fn build(prefer_fortran: bool) -> Self {
        let t0 = Instant::now();
        let sz = PBR_TEX_SIZE;
        let mut results: Vec<(Vec<f32>, bool)> = (0..PBR_NUM_KINDS)
            .map(|_| (Vec::new(), false))
            .collect();

        std::thread::scope(|s| {
            for (kind, slot) in results.iter_mut().enumerate() {
                s.spawn(move || {
                    *slot = synth_pbr_tex_f90(sz, kind as i32, prefer_fortran);
                });
            }
        });

        let used_fortran = results.iter().all(|r| r.1);
        let maps = results.into_iter().map(|r| r.0).collect();
        let synth_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Self {
            size: sz,
            maps,
            synth_ms,
            used_fortran,
        }
    }

    /// Seamless periodic bilinear sample of `(albedo, roughness, tangent_normal, micro_ao)`.
    #[inline]
    pub fn sample(&self, kind: usize, u: f32, v: f32) -> PbrTexel {
        let sz = self.size;
        let mask = sz - 1;
        let buf = &self.maps[kind];
        let fu = u.rem_euclid(1.0) * (sz as f32);
        let fv = v.rem_euclid(1.0) * (sz as f32);
        let x0 = (fu as usize) & mask;
        let y0 = (fv as usize) & mask;
        let x1 = (x0 + 1) & mask;
        let y1 = (y0 + 1) & mask;
        let tx = fu - fu.floor();
        let ty = fv - fv.floor();
        let w00 = (1.0 - tx) * (1.0 - ty);
        let w10 = tx * (1.0 - ty);
        let w01 = (1.0 - tx) * ty;
        let w11 = tx * ty;

        let i00 = (y0 * sz + x0) * 8;
        let i10 = (y0 * sz + x1) * 8;
        let i01 = (y1 * sz + x0) * 8;
        let i11 = (y1 * sz + x1) * 8;

        let mut out = [0.0_f32; 8];
        for c in 0..8 {
            out[c] = buf[i00 + c] * w00 + buf[i10 + c] * w10 + buf[i01 + c] * w01 + buf[i11 + c] * w11;
        }
        PbrTexel {
            albedo: Vec3::new(out[0], out[1], out[2]),
            rough: out[3],
            tangent_n: Vec3::new(out[4], out[5], out[6]).norm(),
            ao: out[7],
        }
    }
}
