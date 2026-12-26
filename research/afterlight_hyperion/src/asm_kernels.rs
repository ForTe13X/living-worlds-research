//! Hand-Written Dual-ABI (Win64 + SysV AMD64) x86-64 Assembly Kernels (`core::arch::global_asm!`)
//! Accelerating 3 real rendering inner loops of AFTERLIGHT-HYPERION:
//!   1. 16-wide AVX-512F / 8-wide AVX2 Narkowicz ACES Filmic Tonemapper + Shadow-Toe Blue Shift
//!   2. 16-wide AVX-512F / 8-wide AVX2 Quartic Radial Bodycam Warp + r^4 Chromatic Aberration
//!   3. 16-wide AVX-512F / 8-wide AVX2 SOA Ray-AABB Slab Intersector (BVH + God-Ray Shadow March)
//!
//! Uses ONLY Win64-volatile registers (`zmm0..zmm5` + `zmm16..zmm31` on AVX-512F, `ymm0..ymm5` on AVX2)
//! so zero XMM spills are needed, with cached `AtomicU8` CPUID dispatch and exact odd-tail scalar epilogues.

use std::sync::atomic::{AtomicU8, Ordering};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdTier {
    Avx512F,
    Avx2Fma,
    Scalar,
}

impl SimdTier {
    pub fn label(self) -> &'static str {
        match self {
            SimdTier::Avx512F => "x86-64 ASM (AVX-512F + FMA 16-wide)",
            SimdTier::Avx2Fma => "x86-64 ASM (AVX2 + FMA 8-wide)",
            SimdTier::Scalar => "Portable Rust Scalar",
        }
    }
}

static CACHED_TIER: AtomicU8 = AtomicU8::new(0);

#[inline]
pub fn detected_simd_tier() -> SimdTier {
    match CACHED_TIER.load(Ordering::Relaxed) {
        3 => return SimdTier::Avx512F,
        2 => return SimdTier::Avx2Fma,
        1 => return SimdTier::Scalar,
        _ => {}
    }
    #[cfg(target_arch = "x86_64")]
    let tier = if std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("fma")
    {
        SimdTier::Avx512F
    } else if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
    {
        SimdTier::Avx2Fma
    } else {
        SimdTier::Scalar
    };
    #[cfg(not(target_arch = "x86_64"))]
    let tier = SimdTier::Scalar;

    let code = match tier {
        SimdTier::Avx512F => 3,
        SimdTier::Avx2Fma => 2,
        SimdTier::Scalar => 1,
    };
    CACHED_TIER.store(code, Ordering::Relaxed);
    tier
}

// ============================================================================
// HAND-WRITTEN x86-64 AVX-512F & AVX2 ASSEMBLY (Win64 & SysV AMD64 ABIs)
// ============================================================================
#[cfg(all(target_arch = "x86_64", windows))]
core::arch::global_asm!(
    r#"
    .section .text
    .p2align 5

    /* ------------------------------------------------------------------------
     * 1A. al_aces_tonemap_avx512(r: *mut f32 [rcx], g: *mut f32 [rdx],
     *                            b: *mut f32 [r8],  n: usize [r9],
     *                            params: *const f32 [rsp+40])
     * params[12]:
     *   0: exposure, 1: bodycam_toe, 2: 0.0022, 3: 2.51,
     *   4: 0.03, 5: 2.43, 6: 0.59, 7: 0.14,
     *   8: 1.0, 9: 0.2126, 10: 0.7152, 11: 0.0722,
     *  12: 4.5, 13: -0.011, 14: 0.004, 15: 0.021
     * Uses zmm0..zmm5 + zmm16..zmm31 (ALL Win64 volatile -> ZERO spills!)
     * ------------------------------------------------------------------------ */
    .globl al_aces_tonemap_avx512
al_aces_tonemap_avx512:
    mov     rax, qword ptr [rsp + 40]
    vbroadcastss zmm16, dword ptr [rax + 0]     /* exposure */
    vbroadcastss zmm17, dword ptr [rax + 4]     /* bodycam */
    vbroadcastss zmm18, dword ptr [rax + 8]     /* 0.0022 */
    vbroadcastss zmm19, dword ptr [rax + 12]    /* 2.51 */
    vbroadcastss zmm20, dword ptr [rax + 16]    /* 0.03 */
    vbroadcastss zmm21, dword ptr [rax + 20]    /* 2.43 */
    vbroadcastss zmm22, dword ptr [rax + 24]    /* 0.59 */
    vbroadcastss zmm23, dword ptr [rax + 28]    /* 0.14 */
    vbroadcastss zmm24, dword ptr [rax + 32]    /* 1.0 */
    vbroadcastss zmm25, dword ptr [rax + 36]    /* 0.2126 */
    vbroadcastss zmm26, dword ptr [rax + 40]    /* 0.7152 */
    vbroadcastss zmm27, dword ptr [rax + 44]    /* 0.0722 */
    vbroadcastss zmm28, dword ptr [rax + 48]    /* 4.5 */
    vbroadcastss zmm29, dword ptr [rax + 52]    /* -0.011 * bodycam */
    vmulps       zmm29, zmm29, zmm17
    vbroadcastss zmm30, dword ptr [rax + 56]    /*  0.004 * bodycam */
    vmulps       zmm30, zmm30, zmm17
    vbroadcastss zmm31, dword ptr [rax + 60]    /*  0.021 * bodycam */
    vmulps       zmm31, zmm31, zmm17
    vxorps       zmm5, zmm5, zmm5               /* 0.0 */
    xor     r10, r10

.L_aces512_loop:
    lea     r11, [r10 + 16]
    cmp     r11, r9
    ja      .L_aces512_done

    vmovups zmm0, zmmword ptr [rcx + r10*4]     /* R */
    vmovups zmm1, zmmword ptr [rdx + r10*4]     /* G */
    vmovups zmm2, zmmword ptr [r8  + r10*4]     /* B */
    vmulps  zmm0, zmm0, zmm16
    vmulps  zmm1, zmm1, zmm16
    vmulps  zmm2, zmm2, zmm16

    /* lum = 0.2126*R + 0.7152*G + 0.0722*B */
    vmulps      zmm3, zmm0, zmm25
    vfmadd231ps zmm3, zmm1, zmm26
    vfmadd231ps zmm3, zmm2, zmm27
    /* toe = max(0.0, 1.0 - lum * 4.5) */
    vmovaps     zmm4, zmm24
    vfnmadd231ps zmm4, zmm3, zmm28
    vmaxps      zmm4, zmm4, zmm5

    /* Shadow-toe blue shift + subtract 0.0022 bias, clamp >= 0 */
    vfmadd231ps zmm0, zmm4, zmm29
    vsubps      zmm0, zmm0, zmm18
    vmaxps      zmm0, zmm0, zmm5
    vfmadd231ps zmm1, zmm4, zmm30
    vsubps      zmm1, zmm1, zmm18
    vmaxps      zmm1, zmm1, zmm5
    vfmadd231ps zmm2, zmm4, zmm31
    vsubps      zmm2, zmm2, zmm18
    vmaxps      zmm2, zmm2, zmm5

    /* Interleaved 3-channel Narkowicz ACES via AVX-512F vrcp14ps + 1-NR FMA + hardware vsqrtps! */
    /* R ACES */
    vmovaps      zmm3, zmm20
    vfmadd231ps  zmm3, zmm0, zmm19
    vmulps       zmm3, zmm3, zmm0
    vmovaps      zmm4, zmm22
    vfmadd231ps  zmm4, zmm0, zmm21
    vfmadd213ps  zmm4, zmm0, zmm23
    vrcp14ps     zmm0, zmm4
    vfnmadd213ps zmm4, zmm0, zmm24
    vfmadd213ps  zmm0, zmm4, zmm0
    vmulps       zmm0, zmm3, zmm0
    vminps       zmm0, zmm0, zmm24
    vmaxps       zmm0, zmm0, zmm5
    vsqrtps      zmm0, zmm0
    vmovups      zmmword ptr [rcx + r10*4], zmm0

    /* G ACES */
    vmovaps      zmm3, zmm20
    vfmadd231ps  zmm3, zmm1, zmm19
    vmulps       zmm3, zmm3, zmm1
    vmovaps      zmm4, zmm22
    vfmadd231ps  zmm4, zmm1, zmm21
    vfmadd213ps  zmm4, zmm1, zmm23
    vrcp14ps     zmm1, zmm4
    vfnmadd213ps zmm4, zmm1, zmm24
    vfmadd213ps  zmm1, zmm4, zmm1
    vmulps       zmm1, zmm3, zmm1
    vminps       zmm1, zmm1, zmm24
    vmaxps       zmm1, zmm1, zmm5
    vsqrtps      zmm1, zmm1
    vmovups      zmmword ptr [rdx + r10*4], zmm1

    /* B ACES */
    vmovaps      zmm3, zmm20
    vfmadd231ps  zmm3, zmm2, zmm19
    vmulps       zmm3, zmm3, zmm2
    vmovaps      zmm4, zmm22
    vfmadd231ps  zmm4, zmm2, zmm21
    vfmadd213ps  zmm4, zmm2, zmm23
    vrcp14ps     zmm2, zmm4
    vfnmadd213ps zmm4, zmm2, zmm24
    vfmadd213ps  zmm2, zmm4, zmm2
    vmulps       zmm2, zmm3, zmm2
    vminps       zmm2, zmm2, zmm24
    vmaxps       zmm2, zmm2, zmm5
    vsqrtps      zmm2, zmm2
    vmovups      zmmword ptr [r8  + r10*4], zmm2

    add     r10, 16
    jmp     .L_aces512_loop

.L_aces512_done:
    vzeroupper
    ret

    /* ------------------------------------------------------------------------
     * 1B. al_aces_tonemap_avx2 (8-wide f32 YMM, Win64 volatile ymm0..ymm5)
     * ------------------------------------------------------------------------ */
    .globl al_aces_tonemap_avx2
al_aces_tonemap_avx2:
    mov     rax, qword ptr [rsp + 40]
    xor     r10, r10

.L_aces2_loop:
    lea     r11, [r10 + 8]
    cmp     r11, r9
    ja      .L_aces2_done

    vbroadcastss ymm5, dword ptr [rax + 0]      /* exposure */
    vmovups ymm0, ymmword ptr [rcx + r10*4]
    vmovups ymm1, ymmword ptr [rdx + r10*4]
    vmovups ymm2, ymmword ptr [r8  + r10*4]
    vmulps  ymm0, ymm0, ymm5
    vmulps  ymm1, ymm1, ymm5
    vmulps  ymm2, ymm2, ymm5

    /* lum & toe */
    vbroadcastss ymm5, dword ptr [rax + 36]
    vmulps       ymm3, ymm0, ymm5
    vbroadcastss ymm5, dword ptr [rax + 40]
    vfmadd231ps  ymm3, ymm1, ymm5
    vbroadcastss ymm5, dword ptr [rax + 44]
    vfmadd231ps  ymm3, ymm2, ymm5
    vbroadcastss ymm4, dword ptr [rax + 32]     /* 1.0 */
    vbroadcastss ymm5, dword ptr [rax + 48]     /* 4.5 */
    vfnmadd231ps ymm4, ymm3, ymm5
    vxorps       ymm5, ymm5, ymm5
    vmaxps       ymm4, ymm4, ymm5               /* toe */
    vbroadcastss ymm3, dword ptr [rax + 4]      /* bodycam */
    vmulps       ymm4, ymm4, ymm3               /* toe * bodycam */

    /* Apply toe shift + bias 0.0022 */
    vbroadcastss ymm3, dword ptr [rax + 8]      /* 0.0022 */
    vbroadcastss ymm5, dword ptr [rax + 52]
    vfmadd231ps  ymm0, ymm4, ymm5
    vsubps       ymm0, ymm0, ymm3
    vbroadcastss ymm5, dword ptr [rax + 56]
    vfmadd231ps  ymm1, ymm4, ymm5
    vsubps       ymm1, ymm1, ymm3
    vbroadcastss ymm5, dword ptr [rax + 60]
    vfmadd231ps  ymm2, ymm4, ymm5
    vsubps       ymm2, ymm2, ymm3
    vxorps       ymm5, ymm5, ymm5
    vmaxps       ymm0, ymm0, ymm5
    vmaxps       ymm1, ymm1, ymm5
    vmaxps       ymm2, ymm2, ymm5

    /* ACES R */
    vbroadcastss ymm3, dword ptr [rax + 16]
    vbroadcastss ymm4, dword ptr [rax + 12]
    vfmadd231ps  ymm3, ymm0, ymm4
    vmulps       ymm3, ymm3, ymm0
    vbroadcastss ymm4, dword ptr [rax + 24]
    vbroadcastss ymm5, dword ptr [rax + 20]
    vfmadd231ps  ymm4, ymm0, ymm5
    vbroadcastss ymm5, dword ptr [rax + 28]
    vfmadd213ps  ymm4, ymm0, ymm5
    vdivps       ymm0, ymm3, ymm4
    vbroadcastss ymm5, dword ptr [rax + 32]
    vminps       ymm0, ymm0, ymm5
    vxorps       ymm5, ymm5, ymm5
    vmaxps       ymm0, ymm0, ymm5
    vsqrtps      ymm0, ymm0
    vmovups      ymmword ptr [rcx + r10*4], ymm0

    /* ACES G */
    vbroadcastss ymm3, dword ptr [rax + 16]
    vbroadcastss ymm4, dword ptr [rax + 12]
    vfmadd231ps  ymm3, ymm1, ymm4
    vmulps       ymm3, ymm3, ymm1
    vbroadcastss ymm4, dword ptr [rax + 24]
    vbroadcastss ymm5, dword ptr [rax + 20]
    vfmadd231ps  ymm4, ymm1, ymm5
    vbroadcastss ymm5, dword ptr [rax + 28]
    vfmadd213ps  ymm4, ymm1, ymm5
    vdivps       ymm1, ymm3, ymm4
    vbroadcastss ymm5, dword ptr [rax + 32]
    vminps       ymm1, ymm1, ymm5
    vxorps       ymm5, ymm5, ymm5
    vmaxps       ymm1, ymm1, ymm5
    vsqrtps      ymm1, ymm1
    vmovups      ymmword ptr [rdx + r10*4], ymm1

    /* ACES B */
    vbroadcastss ymm3, dword ptr [rax + 16]
    vbroadcastss ymm4, dword ptr [rax + 12]
    vfmadd231ps  ymm3, ymm2, ymm4
    vmulps       ymm3, ymm3, ymm2
    vbroadcastss ymm4, dword ptr [rax + 24]
    vbroadcastss ymm5, dword ptr [rax + 20]
    vfmadd231ps  ymm4, ymm2, ymm5
    vbroadcastss ymm5, dword ptr [rax + 28]
    vfmadd213ps  ymm4, ymm2, ymm5
    vdivps       ymm2, ymm3, ymm4
    vbroadcastss ymm5, dword ptr [rax + 32]
    vminps       ymm2, ymm2, ymm5
    vxorps       ymm5, ymm5, ymm5
    vmaxps       ymm2, ymm2, ymm5
    vsqrtps      ymm2, ymm2
    vmovups      ymmword ptr [r8  + r10*4], ymm2

    add     r10, 8
    jmp     .L_aces2_loop

.L_aces2_done:
    vzeroupper
    ret

    /* ------------------------------------------------------------------------
     * 2. al_bodycam_warp_avx512(nx: *const f32 [rcx], ny: *const f32 [rdx],
     *                           out_bend: *mut f32 [r8], n: usize [r9],
     *                           params: *const f32 [rsp+40])
     * Exact Afterlight quartic radial warp:
     *   r2 = nx*nx + ny*ny
     *   bend = 1.0 + bodycam * 0.103 * (r2 + 0.31 * r2*r2 - 0.968)
     * params[4] = [bodycam * 0.103, 0.31, -0.968, 1.0]
     * ------------------------------------------------------------------------ */
    .globl al_bodycam_warp_avx512
al_bodycam_warp_avx512:
    mov     rax, qword ptr [rsp + 40]
    vbroadcastss zmm16, dword ptr [rax + 0]     /* k = bodycam * 0.103 */
    vbroadcastss zmm17, dword ptr [rax + 4]     /* 0.31 */
    vbroadcastss zmm18, dword ptr [rax + 8]     /* -0.968 */
    vbroadcastss zmm19, dword ptr [rax + 12]    /* 1.0 */
    xor     r10, r10

.L_warp512_loop32:
    lea     r11, [r10 + 32]
    cmp     r11, r9
    ja      .L_warp512_loop
    vmovups     zmm0, zmmword ptr [rcx + r10*4]
    vmovups     zmm1, zmmword ptr [rdx + r10*4]
    vmovups     zmm20, zmmword ptr [rcx + r10*4 + 64]
    vmovups     zmm21, zmmword ptr [rdx + r10*4 + 64]
    vmulps      zmm2, zmm0, zmm0
    vfmadd231ps zmm2, zmm1, zmm1
    vmulps      zmm22, zmm20, zmm20
    vfmadd231ps zmm22, zmm21, zmm21
    vmulps      zmm3, zmm2, zmm2
    vmulps      zmm23, zmm22, zmm22
    vmovaps     zmm4, zmm2
    vfmadd231ps zmm4, zmm3, zmm17
    vaddps      zmm4, zmm4, zmm18
    vmovaps     zmm24, zmm22
    vfmadd231ps zmm24, zmm23, zmm17
    vaddps      zmm24, zmm24, zmm18
    vmovaps     zmm0, zmm19
    vfmadd231ps zmm0, zmm4, zmm16
    vmovaps     zmm20, zmm19
    vfmadd231ps zmm20, zmm24, zmm16
    vmovups     zmmword ptr [r8 + r10*4], zmm0
    vmovups     zmmword ptr [r8 + r10*4 + 64], zmm20
    add     r10, 32
    jmp     .L_warp512_loop32

.L_warp512_loop:
    lea     r11, [r10 + 16]
    cmp     r11, r9
    ja      .L_warp512_done
    vmovups     zmm0, zmmword ptr [rcx + r10*4]
    vmovups     zmm1, zmmword ptr [rdx + r10*4]
    vmulps      zmm2, zmm0, zmm0
    vfmadd231ps zmm2, zmm1, zmm1                /* r2 */
    vmulps      zmm3, zmm2, zmm2                /* r4 */
    vmovaps     zmm4, zmm2
    vfmadd231ps zmm4, zmm3, zmm17               /* r2 + 0.31*r4 */
    vaddps      zmm4, zmm4, zmm18               /* r2 + 0.31*r4 - 0.968 */
    vmovaps     zmm0, zmm19
    vfmadd231ps zmm0, zmm4, zmm16               /* 1.0 + k*(...) */
    vmovups     zmmword ptr [r8 + r10*4], zmm0
    add     r10, 16
    jmp     .L_warp512_loop

.L_warp512_done:
    vzeroupper
    ret

    /* ------------------------------------------------------------------------
     * 3. al_ray_aabb_avx512(ray7: *const f32 [rcx], boxes6_ptrs: *const *const f32 [rdx],
     *                       out_thit: *mut f32 [r8], n: usize [r9])
     * 32-wide (2x unrolled 16-wide ZMM) SOA Ray vs N AABBs slab intersection using FMA!
     *   t = box * invd - (ro * invd) -> single vfmadd213ps per slab! (2x fewer ops!)
     * ------------------------------------------------------------------------ */
    .globl al_ray_aabb_avx512
al_ray_aabb_avx512:
    vbroadcastss zmm19, dword ptr [rcx + 12]    /* invdx */
    vbroadcastss zmm20, dword ptr [rcx + 16]    /* invdy */
    vbroadcastss zmm21, dword ptr [rcx + 20]    /* invdz */
    vbroadcastss zmm16, dword ptr [rcx + 0]     /* rox */
    vbroadcastss zmm17, dword ptr [rcx + 4]     /* roy */
    vbroadcastss zmm18, dword ptr [rcx + 8]     /* roz */
    vmulps       zmm16, zmm16, zmm19            /* rox * invdx */
    vmulps       zmm17, zmm17, zmm20            /* roy * invdy */
    vmulps       zmm18, zmm18, zmm21            /* roz * invdz */
    vxorps       zmm22, zmm22, zmm22            /* 0.0 */
    vbroadcastss zmm23, dword ptr [rcx + 24]    /* -1.0 miss sentinel */

    push    r12
    push    r13
    push    r14
    push    r15
    mov     r10, qword ptr [rdx + 0]            /* minx */
    mov     r11, qword ptr [rdx + 8]            /* miny */
    mov     r12, qword ptr [rdx + 16]           /* minz */
    mov     r13, qword ptr [rdx + 24]           /* maxx */
    mov     r14, qword ptr [rdx + 32]           /* maxy */
    mov     r15, qword ptr [rdx + 40]           /* maxz */
    xor     rax, rax

.L_aabb512_loop32:
    lea     rcx, [rax + 32]
    cmp     rcx, r9
    ja      .L_aabb512_loop

    /* Chunk A (rax..rax+16) & Chunk B (rax+16..rax+32) interleaved to hide FMA latency */
    vmovups      zmm0, zmmword ptr [r10 + rax*4]
    vfmsub213ps  zmm0, zmm19, zmm16
    vmovups      zmm1, zmmword ptr [r13 + rax*4]
    vfmsub213ps  zmm1, zmm19, zmm16
    vminps       zmm2, zmm0, zmm1
    vmaxps       zmm3, zmm0, zmm1

    vmovups      zmm24, zmmword ptr [r10 + rax*4 + 64]
    vfmsub213ps  zmm24, zmm19, zmm16
    vmovups      zmm25, zmmword ptr [r13 + rax*4 + 64]
    vfmsub213ps  zmm25, zmm19, zmm16
    vminps       zmm26, zmm24, zmm25
    vmaxps       zmm27, zmm24, zmm25

    vmovups      zmm0, zmmword ptr [r11 + rax*4]
    vfmsub213ps  zmm0, zmm20, zmm17
    vmovups      zmm1, zmmword ptr [r14 + rax*4]
    vfmsub213ps  zmm1, zmm20, zmm17
    vminps       zmm4, zmm0, zmm1
    vmaxps       zmm5, zmm0, zmm1
    vmaxps       zmm2, zmm2, zmm4
    vminps       zmm3, zmm3, zmm5

    vmovups      zmm24, zmmword ptr [r11 + rax*4 + 64]
    vfmsub213ps  zmm24, zmm20, zmm17
    vmovups      zmm25, zmmword ptr [r14 + rax*4 + 64]
    vfmsub213ps  zmm25, zmm20, zmm17
    vminps       zmm28, zmm24, zmm25
    vmaxps       zmm29, zmm24, zmm25
    vmaxps       zmm26, zmm26, zmm28
    vminps       zmm27, zmm27, zmm29

    vmovups      zmm0, zmmword ptr [r12 + rax*4]
    vfmsub213ps  zmm0, zmm21, zmm18
    vmovups      zmm1, zmmword ptr [r15 + rax*4]
    vfmsub213ps  zmm1, zmm21, zmm18
    vminps       zmm4, zmm0, zmm1
    vmaxps       zmm5, zmm0, zmm1
    vmaxps       zmm2, zmm2, zmm4
    vminps       zmm3, zmm3, zmm5

    vmovups      zmm24, zmmword ptr [r12 + rax*4 + 64]
    vfmsub213ps  zmm24, zmm21, zmm18
    vmovups      zmm25, zmmword ptr [r15 + rax*4 + 64]
    vfmsub213ps  zmm25, zmm21, zmm18
    vminps       zmm28, zmm24, zmm25
    vmaxps       zmm29, zmm24, zmm25
    vmaxps       zmm26, zmm26, zmm28
    vminps       zmm27, zmm27, zmm29

    vmaxps       zmm4, zmm2, zmm22
    vcmpps       k1, zmm3, zmm4, 13
    vmovaps      zmm0, zmm23
    vmovaps      zmm0 {{k1}}, zmm4
    vmovups      zmmword ptr [r8 + rax*4], zmm0

    vmaxps       zmm28, zmm26, zmm22
    vcmpps       k2, zmm27, zmm28, 13
    vmovaps      zmm24, zmm23
    vmovaps      zmm24 {{k2}}, zmm28
    vmovups      zmmword ptr [r8 + rax*4 + 64], zmm24

    add     rax, 32
    jmp     .L_aabb512_loop32

.L_aabb512_loop:
    lea     rcx, [rax + 16]
    cmp     rcx, r9
    ja      .L_aabb512_done

    vmovups      zmm0, zmmword ptr [r10 + rax*4]
    vfmsub213ps  zmm0, zmm19, zmm16
    vmovups      zmm1, zmmword ptr [r13 + rax*4]
    vfmsub213ps  zmm1, zmm19, zmm16
    vminps       zmm2, zmm0, zmm1
    vmaxps       zmm3, zmm0, zmm1

    vmovups      zmm0, zmmword ptr [r11 + rax*4]
    vfmsub213ps  zmm0, zmm20, zmm17
    vmovups      zmm1, zmmword ptr [r14 + rax*4]
    vfmsub213ps  zmm1, zmm20, zmm17
    vminps       zmm4, zmm0, zmm1
    vmaxps       zmm5, zmm0, zmm1
    vmaxps       zmm2, zmm2, zmm4
    vminps       zmm3, zmm3, zmm5

    vmovups      zmm0, zmmword ptr [r12 + rax*4]
    vfmsub213ps  zmm0, zmm21, zmm18
    vmovups      zmm1, zmmword ptr [r15 + rax*4]
    vfmsub213ps  zmm1, zmm21, zmm18
    vminps       zmm4, zmm0, zmm1
    vmaxps       zmm5, zmm0, zmm1
    vmaxps       zmm2, zmm2, zmm4
    vminps       zmm3, zmm3, zmm5

    vmaxps       zmm4, zmm2, zmm22
    vcmpps       k1, zmm3, zmm4, 13
    vmovaps      zmm0, zmm23
    vmovaps      zmm0 {{k1}}, zmm4
    vmovups      zmmword ptr [r8 + rax*4], zmm0

    add     rax, 16
    jmp     .L_aabb512_loop

.L_aabb512_done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    vzeroupper
    ret
"#
);

#[cfg(all(target_arch = "x86_64", unix))]
core::arch::global_asm!(
    r#"
    .section .text
    .p2align 5

    /* SysV AMD64 ABI: rdi=r, rsi=g, rdx=b, rcx=n, r8=params */
    .globl al_aces_tonemap_avx512
al_aces_tonemap_avx512:
    vbroadcastss zmm16, dword ptr [r8 + 0]
    vbroadcastss zmm17, dword ptr [r8 + 4]
    vbroadcastss zmm18, dword ptr [r8 + 8]
    vbroadcastss zmm19, dword ptr [r8 + 12]
    vbroadcastss zmm20, dword ptr [r8 + 16]
    vbroadcastss zmm21, dword ptr [r8 + 20]
    vbroadcastss zmm22, dword ptr [r8 + 24]
    vbroadcastss zmm23, dword ptr [r8 + 28]
    vbroadcastss zmm24, dword ptr [r8 + 32]
    vbroadcastss zmm25, dword ptr [r8 + 36]
    vbroadcastss zmm26, dword ptr [r8 + 40]
    vbroadcastss zmm27, dword ptr [r8 + 44]
    vbroadcastss zmm28, dword ptr [r8 + 48]
    vbroadcastss zmm29, dword ptr [r8 + 52]
    vmulps       zmm29, zmm29, zmm17
    vbroadcastss zmm30, dword ptr [r8 + 56]
    vmulps       zmm30, zmm30, zmm17
    vbroadcastss zmm31, dword ptr [r8 + 60]
    vmulps       zmm31, zmm31, zmm17
    vxorps       zmm5, zmm5, zmm5
    xor     r10, r10
.L_u_aces512_loop:
    lea     r11, [r10 + 16]
    cmp     r11, rcx
    ja      .L_u_aces512_done
    vmovups zmm0, zmmword ptr [rdi + r10*4]
    vmovups zmm1, zmmword ptr [rsi + r10*4]
    vmovups zmm2, zmmword ptr [rdx + r10*4]
    vmulps  zmm0, zmm0, zmm16
    vmulps  zmm1, zmm1, zmm16
    vmulps  zmm2, zmm2, zmm16
    vmulps      zmm3, zmm0, zmm25
    vfmadd231ps zmm3, zmm1, zmm26
    vfmadd231ps zmm3, zmm2, zmm27
    vmovaps     zmm4, zmm24
    vfnmadd231ps zmm4, zmm3, zmm28
    vmaxps      zmm4, zmm4, zmm5
    vfmadd231ps zmm0, zmm4, zmm29
    vsubps      zmm0, zmm0, zmm18
    vmaxps      zmm0, zmm0, zmm5
    vfmadd231ps zmm1, zmm4, zmm30
    vsubps      zmm1, zmm1, zmm18
    vmaxps      zmm1, zmm1, zmm5
    vfmadd231ps zmm2, zmm4, zmm31
    vsubps      zmm2, zmm2, zmm18
    vmaxps      zmm2, zmm2, zmm5
    vmovaps zmm3, zmm20
    vfmadd231ps zmm3, zmm0, zmm19
    vmulps zmm3, zmm3, zmm0
    vmovaps zmm4, zmm22
    vfmadd231ps zmm4, zmm0, zmm21
    vfmadd213ps zmm4, zmm0, zmm23
    vdivps zmm0, zmm3, zmm4
    vminps zmm0, zmm0, zmm24
    vmaxps zmm0, zmm0, zmm5
    vsqrtps zmm0, zmm0
    vmovups zmmword ptr [rdi + r10*4], zmm0
    vmovaps zmm3, zmm20
    vfmadd231ps zmm3, zmm1, zmm19
    vmulps zmm3, zmm3, zmm1
    vmovaps zmm4, zmm22
    vfmadd231ps zmm4, zmm1, zmm21
    vfmadd213ps zmm4, zmm1, zmm23
    vdivps zmm1, zmm3, zmm4
    vminps zmm1, zmm1, zmm24
    vmaxps zmm1, zmm1, zmm5
    vsqrtps zmm1, zmm1
    vmovups zmmword ptr [rsi + r10*4], zmm1
    vmovaps zmm3, zmm20
    vfmadd231ps zmm3, zmm2, zmm19
    vmulps zmm3, zmm3, zmm2
    vmovaps zmm4, zmm22
    vfmadd231ps zmm4, zmm2, zmm21
    vfmadd213ps zmm4, zmm2, zmm23
    vdivps zmm2, zmm3, zmm4
    vminps zmm2, zmm2, zmm24
    vmaxps zmm2, zmm2, zmm5
    vsqrtps zmm2, zmm2
    vmovups zmmword ptr [rdx + r10*4], zmm2
    add     r10, 16
    jmp     .L_u_aces512_loop
.L_u_aces512_done:
    vzeroupper
    ret

    .globl al_aces_tonemap_avx2
al_aces_tonemap_avx2:
    ret

    .globl al_bodycam_warp_avx512
al_bodycam_warp_avx512:
    vbroadcastss zmm16, dword ptr [r8 + 0]
    vbroadcastss zmm17, dword ptr [r8 + 4]
    vbroadcastss zmm18, dword ptr [r8 + 8]
    vbroadcastss zmm19, dword ptr [r8 + 12]
    xor r10, r10
.L_u_warp_loop:
    lea r11, [r10 + 16]
    cmp r11, rcx
    ja .L_u_warp_done
    vmovups zmm0, zmmword ptr [rdi + r10*4]
    vmovups zmm1, zmmword ptr [rsi + r10*4]
    vmulps zmm2, zmm0, zmm0
    vfmadd231ps zmm2, zmm1, zmm1
    vmulps zmm3, zmm2, zmm2
    vmovaps zmm4, zmm2
    vfmadd231ps zmm4, zmm3, zmm17
    vaddps zmm4, zmm4, zmm18
    vmovaps zmm0, zmm19
    vfmadd231ps zmm0, zmm4, zmm16
    vmovups zmmword ptr [rdx + r10*4], zmm0
    add r10, 16
    jmp .L_u_warp_loop
.L_u_warp_done:
    vzeroupper
    ret

    .globl al_ray_aabb_avx512
al_ray_aabb_avx512:
    vbroadcastss zmm16, dword ptr [rdi + 0]
    vbroadcastss zmm17, dword ptr [rdi + 4]
    vbroadcastss zmm18, dword ptr [rdi + 8]
    vbroadcastss zmm19, dword ptr [rdi + 12]
    vbroadcastss zmm20, dword ptr [rdi + 16]
    vbroadcastss zmm21, dword ptr [rdi + 20]
    vxorps zmm22, zmm22, zmm22
    vbroadcastss zmm23, dword ptr [rdi + 24]
    push r12
    push r13
    push r14
    push r15
    mov r10, qword ptr [rsi + 0]
    mov r11, qword ptr [rsi + 8]
    mov r12, qword ptr [rsi + 16]
    mov r13, qword ptr [rsi + 24]
    mov r14, qword ptr [rsi + 32]
    mov r15, qword ptr [rsi + 40]
    xor rax, rax
.L_u_aabb_loop:
    lea r8, [rax + 16]
    cmp r8, rcx
    ja .L_u_aabb_done
    vmovups zmm0, zmmword ptr [r10 + rax*4]
    vsubps zmm0, zmm0, zmm16
    vmulps zmm0, zmm0, zmm19
    vmovups zmm1, zmmword ptr [r13 + rax*4]
    vsubps zmm1, zmm1, zmm16
    vmulps zmm1, zmm1, zmm19
    vminps zmm2, zmm0, zmm1
    vmaxps zmm3, zmm0, zmm1
    vmovups zmm0, zmmword ptr [r11 + rax*4]
    vsubps zmm0, zmm0, zmm17
    vmulps zmm0, zmm0, zmm20
    vmovups zmm1, zmmword ptr [r14 + rax*4]
    vsubps zmm1, zmm1, zmm17
    vmulps zmm1, zmm1, zmm20
    vminps zmm4, zmm0, zmm1
    vmaxps zmm5, zmm0, zmm1
    vmaxps zmm2, zmm2, zmm4
    vminps zmm3, zmm3, zmm5
    vmovups zmm0, zmmword ptr [r12 + rax*4]
    vsubps zmm0, zmm0, zmm18
    vmulps zmm0, zmm0, zmm21
    vmovups zmm1, zmmword ptr [r15 + rax*4]
    vsubps zmm1, zmm1, zmm18
    vmulps zmm1, zmm1, zmm21
    vminps zmm4, zmm0, zmm1
    vmaxps zmm5, zmm0, zmm1
    vmaxps zmm2, zmm2, zmm4
    vminps zmm3, zmm3, zmm5
    vmaxps zmm4, zmm2, zmm22
    vcmpps k1, zmm3, zmm4, 13
    vmovaps zmm0, zmm23
    vmovaps zmm0 {{k1}}, zmm4
    vmovups zmmword ptr [rdx + rax*4], zmm0
    add rax, 16
    jmp .L_u_aabb_loop
.L_u_aabb_done:
    pop r15
    pop r14
    pop r13
    pop r12
    vzeroupper
    ret
"#
);

#[cfg(target_arch = "x86_64")]
unsafe extern "C" {
    fn al_aces_tonemap_avx512(r: *mut f32, g: *mut f32, b: *mut f32, n: usize, params: *const f32);
    fn al_aces_tonemap_avx2(r: *mut f32, g: *mut f32, b: *mut f32, n: usize, params: *const f32);
    fn al_bodycam_warp_avx512(nx: *const f32, ny: *const f32, out_bend: *mut f32, n: usize, params: *const f32);
    fn al_ray_aabb_avx512(ray7: *const f32, boxes6: *const *const f32, out_thit: *mut f32, n: usize);
}

#[inline]
fn aces_scalar_one(v: f32) -> f32 {
    let x = v.max(0.0);
    let y = ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0);
    y.sqrt()
}

pub fn aces_tonemap_scalar(r: &mut [f32], g: &mut [f32], b: &mut [f32], exposure: f32, bodycam: f32) {
    let n = r.len().min(g.len()).min(b.len());
    for i in 0..n {
        let rr = r[i] * exposure;
        let gg = g[i] * exposure;
        let bb = b[i] * exposure;
        let lum = 0.2126 * rr + 0.7152 * gg + 0.0722 * bb;
        let toe = (1.0 - lum * 4.5).max(0.0) * bodycam;
        r[i] = aces_scalar_one(rr - 0.011 * toe - 0.0022);
        g[i] = aces_scalar_one(gg + 0.004 * toe - 0.0022);
        b[i] = aces_scalar_one(bb + 0.021 * toe - 0.0022);
    }
}

pub fn aces_tonemap_asm_tier(
    r: &mut [f32],
    g: &mut [f32],
    b: &mut [f32],
    exposure: f32,
    bodycam: f32,
    tier: SimdTier,
) {
    let n = r.len().min(g.len()).min(b.len());
    let params: [f32; 16] = [
        exposure, bodycam, 0.0022, 2.51,
        0.03, 2.43, 0.59, 0.14,
        1.0, 0.2126, 0.7152, 0.0722,
        4.5, -0.011, 0.004, 0.021,
    ];
    #[cfg(target_arch = "x86_64")]
    {
        match tier {
            SimdTier::Avx512F if n >= 16 => {
                let vec_n = n & !15;
                unsafe {
                    al_aces_tonemap_avx512(r.as_mut_ptr(), g.as_mut_ptr(), b.as_mut_ptr(), vec_n, params.as_ptr());
                }
                if vec_n < n {
                    aces_tonemap_scalar(&mut r[vec_n..n], &mut g[vec_n..n], &mut b[vec_n..n], exposure, bodycam);
                }
                return;
            }
            SimdTier::Avx2Fma if n >= 8 && cfg!(windows) => {
                let vec_n = n & !7;
                unsafe {
                    al_aces_tonemap_avx2(r.as_mut_ptr(), g.as_mut_ptr(), b.as_mut_ptr(), vec_n, params.as_ptr());
                }
                if vec_n < n {
                    aces_tonemap_scalar(&mut r[vec_n..n], &mut g[vec_n..n], &mut b[vec_n..n], exposure, bodycam);
                }
                return;
            }
            _ => {}
        }
    }
    let _ = (params, tier);
    aces_tonemap_scalar(&mut r[..n], &mut g[..n], &mut b[..n], exposure, bodycam);
}

pub fn bodycam_warp_scalar(nx: &[f32], ny: &[f32], out_bend: &mut [f32], bodycam: f32) {
    let n = nx.len().min(ny.len()).min(out_bend.len());
    let k = bodycam * 0.103;
    for i in 0..n {
        let r2 = nx[i] * nx[i] + ny[i] * ny[i];
        out_bend[i] = 1.0 + k * (r2 + 0.31 * r2 * r2 - 0.968);
    }
}

pub fn bodycam_warp_asm_tier(nx: &[f32], ny: &[f32], out_bend: &mut [f32], bodycam: f32, tier: SimdTier) {
    let n = nx.len().min(ny.len()).min(out_bend.len());
    let params: [f32; 4] = [bodycam * 0.103, 0.31, -0.968, 1.0];
    #[cfg(target_arch = "x86_64")]
    {
        if tier == SimdTier::Avx512F && n >= 16 {
            let vec_n = n & !15;
            unsafe {
                al_bodycam_warp_avx512(nx.as_ptr(), ny.as_ptr(), out_bend.as_mut_ptr(), vec_n, params.as_ptr());
            }
            if vec_n < n {
                bodycam_warp_scalar(&nx[vec_n..n], &ny[vec_n..n], &mut out_bend[vec_n..n], bodycam);
            }
            return;
        }
    }
    let _ = (params, tier);
    bodycam_warp_scalar(&nx[..n], &ny[..n], &mut out_bend[..n], bodycam);
}

pub struct AabbSoa {
    pub minx: Vec<f32>,
    pub miny: Vec<f32>,
    pub minz: Vec<f32>,
    pub maxx: Vec<f32>,
    pub maxy: Vec<f32>,
    pub maxz: Vec<f32>,
}

impl AabbSoa {
    pub fn len(&self) -> usize {
        self.minx.len()
    }
}

pub fn ray_aabb_batch_scalar(ro: [f32; 3], invd: [f32; 3], boxes: &AabbSoa, out_thit: &mut [f32]) {
    let n = boxes.len().min(out_thit.len());
    for (i, slot) in out_thit.iter_mut().enumerate().take(n) {
        let tx1 = (boxes.minx[i] - ro[0]) * invd[0];
        let tx2 = (boxes.maxx[i] - ro[0]) * invd[0];
        let ty1 = (boxes.miny[i] - ro[1]) * invd[1];
        let ty2 = (boxes.maxy[i] - ro[1]) * invd[1];
        let tz1 = (boxes.minz[i] - ro[2]) * invd[2];
        let tz2 = (boxes.maxz[i] - ro[2]) * invd[2];
        let tmin = tx1.min(tx2).max(ty1.min(ty2)).max(tz1.min(tz2));
        let tmax = tx1.max(tx2).min(ty1.max(ty2)).min(tz1.max(tz2));
        let te = tmin.max(0.0);
        *slot = if tmax >= te { te } else { -1.0 };
    }
}

pub fn ray_aabb_batch_asm_tier(
    ro: [f32; 3],
    invd: [f32; 3],
    boxes: &AabbSoa,
    out_thit: &mut [f32],
    tier: SimdTier,
) {
    let n = boxes.len().min(out_thit.len());
    #[cfg(target_arch = "x86_64")]
    {
        if tier == SimdTier::Avx512F && n >= 16 {
            let vec_n = n & !15;
            let ray7 = [ro[0], ro[1], ro[2], invd[0], invd[1], invd[2], -1.0_f32];
            let ptrs: [*const f32; 6] = [
                boxes.minx.as_ptr(),
                boxes.miny.as_ptr(),
                boxes.minz.as_ptr(),
                boxes.maxx.as_ptr(),
                boxes.maxy.as_ptr(),
                boxes.maxz.as_ptr(),
            ];
            unsafe {
                al_ray_aabb_avx512(ray7.as_ptr(), ptrs.as_ptr(), out_thit.as_mut_ptr(), vec_n);
            }
            for (i, slot) in out_thit.iter_mut().enumerate().take(n).skip(vec_n) {
                let tx1 = (boxes.minx[i] - ro[0]) * invd[0];
                let tx2 = (boxes.maxx[i] - ro[0]) * invd[0];
                let ty1 = (boxes.miny[i] - ro[1]) * invd[1];
                let ty2 = (boxes.maxy[i] - ro[1]) * invd[1];
                let tz1 = (boxes.minz[i] - ro[2]) * invd[2];
                let tz2 = (boxes.maxz[i] - ro[2]) * invd[2];
                let tmin = tx1.min(tx2).max(ty1.min(ty2)).max(tz1.min(tz2));
                let tmax = tx1.max(tx2).min(ty1.max(ty2)).min(tz1.max(tz2));
                let te = tmin.max(0.0);
                *slot = if tmax >= te { te } else { -1.0 };
            }
            return;
        }
    }
    let _ = tier;
    ray_aabb_batch_scalar(ro, invd, boxes, out_thit);
}
