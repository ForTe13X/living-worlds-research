/* ============================================================================
 * AFTERLIGHT-HYPERION — Standalone Reference x86-64 AVX-512F + FMA Assembly
 * Narkowicz ACES Filmic Tonemapper (16-wide f32 ZMM kernel, Win64 ABI)
 * Assembled cleanly with GNU `as` 2.47 (`as --64 afterlight_simd_x64.S`).
 * ============================================================================ */
    .intel_syntax noprefix
    .text
    .globl afterlight_ref_aces16_avx512
    .p2align 5

/* void afterlight_ref_aces16_avx512(float* x_inout, uint64_t n, const float* params)
 *   rcx = x_inout (16-aligned or unaligned f32 array)
 *   rdx = n (number of floats)
 *   r8  = params[6]: [exposure, sub_bias(0.0022), a(2.51), b(0.03), c(2.43), d(0.59), e(0.14)]
 */
afterlight_ref_aces16_avx512:
    vbroadcastss zmm16, dword ptr [r8 + 0]    /* exposure */
    vbroadcastss zmm17, dword ptr [r8 + 4]    /* 0.0022 */
    vbroadcastss zmm18, dword ptr [r8 + 8]    /* 2.51 */
    vbroadcastss zmm19, dword ptr [r8 + 12]   /* 0.03 */
    vbroadcastss zmm20, dword ptr [r8 + 16]   /* 2.43 */
    vbroadcastss zmm21, dword ptr [r8 + 20]   /* 0.59 */
    vbroadcastss zmm22, dword ptr [r8 + 24]   /* 0.14 */
    vxorps       zmm23, zmm23, zmm23          /* 0.0 */
    vbroadcastss zmm24, dword ptr [r8 + 28]   /* 1.0 */
    xor          r9, r9

.L_loop16:
    lea          rax, [r9 + 16]
    cmp          rax, rdx
    ja           .L_done
    vmovups      zmm0, zmmword ptr [rcx + r9*4]
    vmulps       zmm0, zmm0, zmm16            /* x = hdr * exposure */
    vsubps       zmm0, zmm0, zmm17            /* x -= 0.0022 */
    vmaxps       zmm0, zmm0, zmm23            /* x = max(0, x) */
    vmovaps      zmm1, zmm19
    vfmadd231ps  zmm1, zmm0, zmm18            /* 2.51*x + 0.03 */
    vmulps       zmm1, zmm1, zmm0             /* num = x*(2.51*x + 0.03) */
    vmovaps      zmm2, zmm21
    vfmadd231ps  zmm2, zmm0, zmm20            /* 2.43*x + 0.59 */
    vfmadd213ps  zmm2, zmm0, zmm22            /* den = x*(2.43*x + 0.59) + 0.14 */
    vdivps       zmm0, zmm1, zmm2             /* aces = num / den */
    vminps       zmm0, zmm0, zmm24
    vmaxps       zmm0, zmm0, zmm23
    vsqrtps      zmm0, zmm0                   /* fast gamma encode */
    vmovups      zmmword ptr [rcx + r9*4], zmm0
    add          r9, 16
    jmp          .L_loop16

.L_done:
    vzeroupper
    ret
