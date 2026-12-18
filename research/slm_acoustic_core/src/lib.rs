//! `slm_acoustic_core` — Cleanroom, zero-dependency pure-Rust kernel addressing
//! two open `v48` frontier gaps for `bevy-survival-lab`:
//!
//! 1. **Subsystem A (`acoustics_3d`) — `T5` Spatial Audio & Live Acoustic Soundscape:**
//!    Real-time 3D OBVHS raytraced wall occlusion (`64` deterministic Fibonacci-sphere
//!    rays/source), distance-delayed material-weighted early reflections
//!    (Stone / Wood / Velvet / Glass), Sabine & Eyring `RT60` late reverb estimator,
//!    4-channel Hadamard stereo FDN + Schroeder diffusers, dynamic one-pole occlusion
//!    LPF, and Woodworth spherical-head ITD/ILD spatialization at `48 kHz`.
//!
//! 2. **Subsystem B (`slm_director`) — `T2` Dual-GPU `8060S` System-2 SLM Social Dialogue:**
//!    Frequency-stratified (`0.2–1 Hz` async System 2 on AMD Radeon 8060S `72.35 GiB UMA`
//!    decoupled from `60 Hz` System 1 + RTX 4090 rendering), non-blocking bounded ring
//!    buffers, instant deterministic fallback (`0` frame drops), `64 B` `ResidentDNA`
//!    grounding, FNV-1a Sighting Provenance Ledger, and an `8/8` Adversarial
//!    Prompt-Injection & Hallucination Firewall.

#![forbid(unsafe_code)]
#![warn(clippy::unwrap_used)]

pub mod acoustics_3d;
pub mod slm_director;
pub mod wav_export;

/// Canonical 64-bit FNV-1a offset basis.
pub const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
/// Canonical 64-bit FNV-1a prime.
pub const FNV1A_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Deterministic 64-bit FNV-1a hash over arbitrary bytes.
#[inline]
pub const fn fnv1a_64_update(mut state: u64, bytes: &[u8]) -> u64 {
    let mut i = 0;
    while i < bytes.len() {
        state ^= bytes[i] as u64;
        state = state.wrapping_mul(FNV1A_PRIME);
        i += 1;
    }
    state
}

/// Convenience FNV-1a hash over a single `u64` in little-endian byte order.
#[inline]
pub const fn fnv1a_64_u64(state: u64, value: u64) -> u64 {
    fnv1a_64_update(state, &value.to_le_bytes())
}

/// Cross-vendor integer bit-mix PCG hash (Report 59 parity rule: never `fract(sin())`).
#[inline]
pub const fn pcg_hash_u32(input: u32) -> u32 {
    let state = input.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((state >> ((state >> 28).wrapping_add(4))) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

/// Deterministic `SplitMix64` PRNG for reproducible acoustic/SLM simulations.
#[derive(Clone, Copy, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform float in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        (bits as f32) * (1.0 / 16_777_216.0)
    }

    /// Uniform float in `[lo, hi)`.
    #[inline]
    pub fn range_f32(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }
}
