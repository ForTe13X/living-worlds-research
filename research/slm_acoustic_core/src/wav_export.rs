//! Real audible `48 kHz` 16-bit stereo WAV synthesis, normalization (`-6..-3 dBFS`, `0` clipping),
//! and acoustic A/B walkthrough demo export driven directly by `acoustics_3d::AcousticObvh`.

use std::f32::consts::PI;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::SplitMix64;
use crate::acoustics_3d::{
    AcousticObvh, AcousticSourceInput, ListenerPose, SAMPLE_RATE_HZ, SAMPLE_RATE_U32,
    SourceAcousticState, SpatialSourceDsp, StereoFdnReverb, Vec3, db_to_linear, linear_to_db,
};

/// Exact quantized `i16` WAV verification metrics.
#[derive(Clone, Debug)]
pub struct WavAuditMetrics {
    pub path: String,
    pub sample_rate_hz: u32,
    pub channels: u16,
    pub bits_per_sample: u16,
    pub duration_s: f32,
    pub total_frames: usize,
    pub peak_dbfs: f32,
    pub rms_dbfs: f32,
    pub stereo_correlation: f32,
    pub clipped_samples: usize,
    pub left_rms_dbfs: f32,
    pub right_rms_dbfs: f32,
}

/// Time-sampled acoustic telemetry during the Plaza -> Doorway -> Occluded Timber Interior walk.
#[derive(Clone, Copy, Debug)]
pub struct WalkTelemetryPoint {
    pub time_s: f32,
    pub listener_x: f32,
    pub listener_z: f32,
    pub wall_hits: u8,
    pub occlusion_db: f32,
    pub direct_lpf_hz: f32,
    pub sky_escape_fraction: f32,
    pub rt60_sabine_s: f32,
    pub rt60_eyring_s: f32,
    pub itd_samples: f32,
    pub early_tap_count: u8,
    pub adaptive_interior_stem_gain: f32,
}

/// Procedural street-jazz trio synthesizer (walking upright bass + warm Rhodes/vibes chord voicings
/// + soft brushed ride cymbal) for clearly audible occlusion/LPF and reverb demonstration.
struct StreetJazzSynth {
    rng: SplitMix64,
    brush_lp: f32,
}

impl StreetJazzSynth {
    fn new(seed: u64) -> Self {
        Self {
            rng: SplitMix64::new(seed),
            brush_lp: 0.0,
        }
    }

    /// Generate one mono sample at time `t` seconds (`~108 BPM`, rich harmonics from 73 Hz to 9 kHz).
    #[inline]
    fn sample(&mut self, t: f32) -> f32 {
        let beat = t * 1.8; // 108 BPM
        let bar = (beat * 0.25).floor() as usize;
        let beat_in_bar = beat.fract();

        // Warm jazz progression: Dm9 -> G13 -> Cmaj9 -> A7alt
        let bass_hz = match (bar % 4, (beat.floor() as usize) % 4) {
            (0, 0) => 73.42,  // D2
            (0, 1) => 87.31,  // F2
            (0, 2) => 110.00, // A2
            (0, 3) => 103.83, // Ab2 chromatic walk
            (1, 0) => 98.00,  // G2
            (1, 1) => 123.47, // B2
            (1, 2) => 146.83, // D3
            (1, 3) => 138.59, // C#3
            (2, 0) => 65.41,  // C2
            (2, 1) => 82.41,  // E2
            (2, 2) => 98.00,  // G2
            (2, 3) => 116.54, // Bb2
            (_, 0) => 110.00, // A2
            (_, 1) => 103.83, // Ab2
            (_, 2) => 98.00,  // G2
            _ => 82.41,       // E2
        };

        // Plucked upright acoustic bass (fundamental + warm 2nd/3rd harmonics).
        let bass_env = (-beat_in_bar * 5.2).exp() * (1.0 - (-beat_in_bar * 90.0).exp());
        let bass_ph = 2.0 * PI * bass_hz * t;
        let bass = (bass_ph.sin() + 0.42 * (2.0 * bass_ph).sin() + 0.16 * (3.0 * bass_ph).sin())
            * bass_env
            * 0.34;

        // Warm electric-piano / vibraphone chord comping (mid-high harmonics so LPF occlusion is vivid!).
        let chord: [f32; 4] = match bar % 4 {
            0 => [293.66, 349.23, 440.00, 659.25], // Dm9
            1 => [246.94, 329.63, 392.00, 587.33], // G13
            2 => [261.63, 329.63, 493.88, 587.33], // Cmaj9
            _ => [220.00, 277.18, 392.00, 523.25], // A7#9
        };
        let comp_phase = (beat * 0.5).fract();
        let comp_env = (-comp_phase * 2.8).exp() * (1.0 - (-comp_phase * 120.0).exp());
        let mut keys = 0.0f32;
        for (idx, &f) in chord.iter().enumerate() {
            let w = 2.0 * PI * f * t;
            let fm = (2.0 * PI * f * 2.0 * t).sin() * 0.35 * (-comp_phase * 7.0).exp();
            let detune = 1.0 + (idx as f32 - 1.5) * 0.0012;
            keys += (w * detune + fm).sin() * 0.24 + (2.0 * w).sin() * 0.09;
        }
        keys *= comp_env * 0.24;

        // Bright muted brass melody phrasing (1.5 kHz - 4.5 kHz shimmer — dramatic when walls occlude!).
        let mel_idx = (beat * 2.0).floor() as usize % 8;
        let mel_hz = [587.33, 659.25, 698.46, 880.0, 783.99, 659.25, 587.33, 523.25][mel_idx];
        let mel_sub = (beat * 2.0).fract();
        let mel_env = (mel_sub * PI).sin().powf(0.7) * (-mel_sub * 2.2).exp();
        let vibrato = 1.0 + 0.006 * (2.0 * PI * 5.2 * t).sin();
        let mw = 2.0 * PI * mel_hz * vibrato * t;
        let horn = (mw.sin() + 0.55 * (2.0 * mw).sin() + 0.32 * (3.0 * mw).sin() + 0.18 * (4.0 * mw).sin())
            * mel_env
            * 0.14;

        // Brushed jazz ride cymbal (high-frequency transient shimmer at 3-9 kHz).
        let white = self.rng.next_f32() * 2.0 - 1.0;
        self.brush_lp += 0.22 * (white - self.brush_lp);
        let hi_hat_noise = white - self.brush_lp;
        let swing_phase = (beat * 2.0).fract();
        let brush_env = 0.12 + 0.88 * (-swing_phase * 14.0).exp();
        let brush = hi_hat_noise * brush_env * 0.16;

        bass + keys + horn + brush
    }
}

/// Procedural footstep synthesizer contrasting outdoor Parisian Flagstone (`stone` sharp click)
/// against indoor Oak Parquet (`wood` warm resonant thump).
struct FootstepSynth {
    rng: SplitMix64,
    lp_state: f32,
}

impl FootstepSynth {
    fn new(seed: u64) -> Self {
        Self {
            rng: SplitMix64::new(seed),
            lp_state: 0.0,
        }
    }

    /// Generate one mono footstep sample (`interior_blend`: `0.0 = flagstone`, `1.0 = oak wood`).
    #[inline]
    fn sample(&mut self, t: f32, interior_blend: f32) -> f32 {
        let step_hz = 1.85; // ~111 steps/min brisk walk
        let phase = (t * step_hz).fract();
        let white = self.rng.next_f32() * 2.0 - 1.0;
        self.lp_state += 0.18 * (white - self.lp_state);

        // Flagstone: crisp 2.6 kHz heel strike + stone scuff.
        let stone_env = (-phase * 48.0).exp();
        let stone = ((2.0 * PI * 2_450.0 * t).sin() * 0.25 + (white - self.lp_state) * 0.75) * stone_env;

        // Oak parquet: warm 190 Hz hollow wood floor thud + soft creak transient.
        let wood_env = (-phase * 28.0).exp();
        let wood = ((2.0 * PI * 185.0 * t).sin() * 0.65
            + (2.0 * PI * 420.0 * t).sin() * 0.22
            + self.lp_state * 0.30)
            * wood_env;

        ((1.0 - interior_blend) * stone + interior_blend * wood) * 0.34
    }
}

/// Adaptive interior music stem (warm velvet cello/hearth pad that swells softly indoors).
#[inline]
fn adaptive_interior_pad(t: f32, enclosure_gain: f32) -> f32 {
    if enclosure_gain <= 1e-4 {
        return 0.0;
    }
    let slow_swell = 0.75 + 0.25 * (2.0 * PI * 0.18 * t).sin();
    let f1 = 146.83; // D3
    let f2 = 220.00; // A3
    let f3 = 329.63; // E4
    let pad = 0.45 * (2.0 * PI * f1 * t).sin()
        + 0.32 * (2.0 * PI * f2 * t).sin()
        + 0.20 * (2.0 * PI * f3 * t).sin()
        + 0.08 * (2.0 * PI * f2 * 2.0 * t).sin();
    pad * slow_swell * enclosure_gain * 0.16
}

/// Normalize stereo float buffers to `target_peak_dbfs` (e.g. `-4.5 dBFS`, inside `-6..-3 dBFS`),
/// write standard 16-bit PCM stereo `48 kHz` WAV file, and return exact quantized audit metrics.
pub fn write_normalized_stereo_wav(
    path: &Path,
    left: &[f32],
    right: &[f32],
    target_peak_dbfs: f32,
) -> std::io::Result<WavAuditMetrics> {
    assert_eq!(left.len(), right.len());
    let frames = left.len();
    let mut raw_peak = 0.0f32;
    for i in 0..frames {
        raw_peak = raw_peak.max(left[i].abs()).max(right[i].abs());
    }
    let target_lin = db_to_linear(target_peak_dbfs.clamp(-6.0, -3.0));
    let scale = if raw_peak > 1e-8 {
        target_lin / raw_peak
    } else {
        1.0
    };

    let mut pcm_interleaved = Vec::with_capacity(frames * 2);
    let mut peak_abs_i16 = 0i32;
    let mut clipped_samples = 0usize;
    let mut sum_sq_l = 0.0f64;
    let mut sum_sq_r = 0.0f64;
    let mut sum_lr = 0.0f64;

    for i in 0..frames {
        let fl = (left[i] * scale).clamp(-0.999, 0.999);
        let fr = (right[i] * scale).clamp(-0.999, 0.999);
        let ql = (fl * 32_767.0).round() as i32;
        let qr = (fr * 32_767.0).round() as i32;
        if ql.abs() >= 32_767 {
            clipped_samples += 1;
        }
        if qr.abs() >= 32_767 {
            clipped_samples += 1;
        }
        let sl = ql.clamp(-32_767, 32_767) as i16;
        let sr = qr.clamp(-32_767, 32_767) as i16;
        peak_abs_i16 = peak_abs_i16.max((sl as i32).abs()).max((sr as i32).abs());

        let nl = sl as f64 / 32_768.0;
        let nr = sr as f64 / 32_768.0;
        sum_sq_l += nl * nl;
        sum_sq_r += nr * nr;
        sum_lr += nl * nr;

        pcm_interleaved.push(sl);
        pcm_interleaved.push(sr);
    }

    let data_bytes = (pcm_interleaved.len() * 2) as u32;
    let riff_size = 36 + data_bytes;
    let file = File::create(path)?;
    let mut w = BufWriter::new(file);
    w.write_all(b"RIFF")?;
    w.write_all(&riff_size.to_le_bytes())?;
    w.write_all(b"WAVE")?;
    // fmt chunk
    w.write_all(b"fmt ")?;
    w.write_all(&16u32.to_le_bytes())?; // PCM fmt size
    w.write_all(&1u16.to_le_bytes())?; // PCM format
    w.write_all(&2u16.to_le_bytes())?; // Stereo
    w.write_all(&SAMPLE_RATE_U32.to_le_bytes())?;
    w.write_all(&(SAMPLE_RATE_U32 * 4).to_le_bytes())?; // Byte rate
    w.write_all(&4u16.to_le_bytes())?; // Block align
    w.write_all(&16u16.to_le_bytes())?; // Bits per sample
    // data chunk
    w.write_all(b"data")?;
    w.write_all(&data_bytes.to_le_bytes())?;
    for sample in &pcm_interleaved {
        w.write_all(&sample.to_le_bytes())?;
    }
    w.flush()?;

    let peak_lin = peak_abs_i16 as f32 / 32_768.0;
    let rms_l = (sum_sq_l / frames.max(1) as f64).sqrt() as f32;
    let rms_r = (sum_sq_r / frames.max(1) as f64).sqrt() as f32;
    let rms_total = (0.5 * (sum_sq_l + sum_sq_r) / frames.max(1) as f64).sqrt() as f32;
    let corr_denom = (sum_sq_l * sum_sq_r).sqrt().max(1e-12);
    let stereo_correlation = (sum_lr / corr_denom) as f32;

    Ok(WavAuditMetrics {
        path: path.to_string_lossy().to_string(),
        sample_rate_hz: SAMPLE_RATE_U32,
        channels: 2,
        bits_per_sample: 16,
        duration_s: frames as f32 / SAMPLE_RATE_HZ,
        total_frames: frames,
        peak_dbfs: linear_to_db(peak_lin),
        rms_dbfs: linear_to_db(rms_total),
        stereo_correlation,
        clipped_samples,
        left_rms_dbfs: linear_to_db(rms_l),
        right_rms_dbfs: linear_to_db(rms_r),
    })
}

/// Demo 1 (`acoustics_open_plaza_vs_occluded_interior.wav`, `12.0 s`):
/// Smooth listener walkthrough from Open Flagstone Plaza (`t = 0..4 s`, bright street jazz,
/// crisp stone footsteps) -> Open Tavern Doorway (`t = 4..6.5 s`, doorway diffraction &
/// building timber reflections) -> Occluded Timber Interior behind Stone facade + Wood baffle
/// (`t = 6.5..12 s`, muffled plaza jazz, warm oak footsteps, Eyring FDN reverb + adaptive pad!).
pub fn render_plaza_to_occluded_interior_demo(
    scene: &AcousticObvh,
    output_path: &Path,
) -> std::io::Result<(WavAuditMetrics, Vec<WalkTelemetryPoint>)> {
    const DURATION_S: f32 = 12.0;
    const TOTAL_FRAMES: usize = (DURATION_S * SAMPLE_RATE_HZ) as usize;
    const RAYTRACE_STEP: usize = 800; // 60 Hz acoustic raytrace update!

    let jazz_pos = Vec3::new(-3.2, 1.35, -4.5);
    let interior_hearth_pos = Vec3::new(1.8, 1.4, 7.2);

    let mut jazz_synth = StreetJazzSynth::new(0x4a22_0001);
    let mut foot_synth = FootstepSynth::new(0xf007_0002);
    let mut jazz_dsp = SpatialSourceDsp::new();
    let mut foot_dsp = SpatialSourceDsp::new();
    let mut hearth_dsp = SpatialSourceDsp::new();
    let mut fdn_reverb = StereoFdnReverb::new();

    let mut out_l = vec![0.0f32; TOTAL_FRAMES];
    let mut out_r = vec![0.0f32; TOTAL_FRAMES];
    let mut telemetry = Vec::with_capacity(TOTAL_FRAMES / RAYTRACE_STEP + 2);

    let mut jazz_state = SourceAcousticState::default();
    let mut foot_state = SourceAcousticState::default();
    let mut hearth_state = SourceAcousticState::default();

    for n in 0..TOTAL_FRAMES {
        let t = n as f32 / SAMPLE_RATE_HZ;
        let u = (t / DURATION_S).clamp(0.0, 1.0);

        // Smooth curved walking path:
        // u in [0.0, 0.35]: Open flagstone plaza (-1.4, -5.2) -> (-0.2, -0.8)
        // u in [0.35, 0.55]: Through open doorway (-0.2, -0.8) -> (0.2, 2.2)
        // u in [0.55, 1.0]: Deep into occluded timber interior behind stone facade & wood baffle -> (-3.1, 6.4)
        let (lx, lz) = if u < 0.35 {
            let s = u / 0.35;
            (-1.4 + 1.2 * s, -5.2 + 4.4 * s)
        } else if u < 0.55 {
            let s = (u - 0.35) / 0.20;
            (-0.2 + 0.4 * s, -0.8 + 3.0 * s)
        } else {
            let s = (u - 0.55) / 0.45;
            let smooth = s * s * (3.0 - 2.0 * s);
            (0.2 - 3.3 * smooth, 2.2 + 4.2 * smooth)
        };
        let interior_blend = ((lz + 0.5) / 2.2).clamp(0.0, 1.0);
        let listener = ListenerPose::looking_along(Vec3::new(lx, 1.65, lz), Vec3::new(-0.15, 0.0, 1.0));

        if n.is_multiple_of(RAYTRACE_STEP) {
            jazz_state = scene.evaluate_source(
                listener,
                AcousticSourceInput {
                    source_id: 1,
                    position: jazz_pos,
                    gain: 1.15,
                },
            );
            // Footsteps sit right below the listener with subtle L/R stride sway.
            let stride_x = if ((t * 1.85).floor() as i32) % 2 == 0 { -0.18 } else { 0.18 };
            foot_state = scene.evaluate_source(
                listener,
                AcousticSourceInput {
                    source_id: 2,
                    position: Vec3::new(lx + stride_x, 0.12, lz + 0.15),
                    gain: 0.72,
                },
            );
            hearth_state = scene.evaluate_source(
                listener,
                AcousticSourceInput {
                    source_id: 3,
                    position: interior_hearth_pos,
                    gain: 0.85,
                },
            );
            if n == 0 {
                jazz_dsp.snap_to_state(&jazz_state);
                foot_dsp.snap_to_state(&foot_state);
                hearth_dsp.snap_to_state(&hearth_state);
            }

            if (n / RAYTRACE_STEP).is_multiple_of(3) {
                telemetry.push(WalkTelemetryPoint {
                    time_s: t,
                    listener_x: lx,
                    listener_z: lz,
                    wall_hits: jazz_state.wall_hits,
                    occlusion_db: jazz_state.occlusion_db,
                    direct_lpf_hz: jazz_state.direct_lpf_hz,
                    sky_escape_fraction: jazz_state.sky_escape_fraction,
                    rt60_sabine_s: jazz_state.rt60_sabine_s,
                    rt60_eyring_s: jazz_state.rt60_eyring_s,
                    itd_samples: jazz_state.itd_samples,
                    early_tap_count: jazz_state.early_tap_count,
                    adaptive_interior_stem_gain: interior_blend * jazz_state.enclosure_factor,
                });
            }
        }

        let jazz_mono = jazz_synth.sample(t);
        let foot_mono = foot_synth.sample(t, interior_blend);
        let pad_mono = adaptive_interior_pad(t, interior_blend * jazz_state.enclosure_factor);

        let (jl, jr, jwl, jwr) = jazz_dsp.process_sample(jazz_mono, &jazz_state);
        let (fl, fr, fwl, fwr) = foot_dsp.process_sample(foot_mono, &foot_state);
        let (hl, hr, hwl, hwr) = hearth_dsp.process_sample(pad_mono, &hearth_state);

        // Shared stereo FDN reverb smoothly driven by live raytraced Eyring RT60 & wall damping.
        let active_rt60 = 0.65 * foot_state.rt60_eyring_s + 0.35 * jazz_state.rt60_eyring_s;
        let active_damp = 0.65 * foot_state.mean_refl_lpf_hz + 0.35 * jazz_state.mean_refl_lpf_hz;
        let (rl, rr) = fdn_reverb.process_stereo(
            jwl + fwl + hwl,
            jwr + fwr + hwr,
            active_rt60,
            active_damp,
        );

        // Smooth 30 ms fade-in/fade-out at clip boundaries.
        let fade = (t / 0.03).min(1.0) * ((DURATION_S - t) / 0.03).min(1.0);
        out_l[n] = (jl + fl + hl + rl) * fade;
        out_r[n] = (jr + fr + hr + rr) * fade;
    }

    let metrics = write_normalized_stereo_wav(output_path, &out_l, &out_r, -4.5)?;
    Ok((metrics, telemetry))
}

/// Demo 2 (`acoustics_ab_dry_vs_raytraced_spatial.wav`, `10.0 s`):
/// Direct A/B comparison — Part A (`0.0–4.8 s`) flat unoccluded dry baseline (no OBVHS
/// occlusion, no ITD/ILD, no early reflections, no FDN reverb) vs Part B (`5.2–10.0 s`)
/// full real-time OBVHS raytraced occlusion + ITD/ILD + 8-tap early reflections + Eyring FDN!
pub fn render_ab_dry_vs_raytraced_demo(
    scene: &AcousticObvh,
    output_path: &Path,
) -> std::io::Result<WavAuditMetrics> {
    const DURATION_S: f32 = 10.0;
    const TOTAL_FRAMES: usize = (DURATION_S * SAMPLE_RATE_HZ) as usize;
    const RAYTRACE_STEP: usize = 800;

    let jazz_pos = Vec3::new(-3.2, 1.35, -4.5);
    let mut jazz_synth = StreetJazzSynth::new(0xab01_2026);
    let mut foot_synth = FootstepSynth::new(0xab02_2026);
    let mut jazz_dsp = SpatialSourceDsp::new();
    let mut foot_dsp = SpatialSourceDsp::new();
    let mut fdn_reverb = StereoFdnReverb::new();

    let mut out_l = vec![0.0f32; TOTAL_FRAMES];
    let mut out_r = vec![0.0f32; TOTAL_FRAMES];
    let mut jazz_state = SourceAcousticState::default();
    let mut foot_state = SourceAcousticState::default();

    for n in 0..TOTAL_FRAMES {
        let t = n as f32 / SAMPLE_RATE_HZ;
        let is_part_b = t >= 5.0;
        let local_t = if is_part_b { t - 5.0 } else { t };

        // Same listener motion inside both A and B halves: moving from doorway into occluded timber lounge.
        let s = (local_t / 4.8).clamp(0.0, 1.0);
        let lx = 0.0 - 3.0 * s;
        let lz = -0.6 + 6.8 * s;
        let listener = ListenerPose::looking_along(Vec3::new(lx, 1.65, lz), Vec3::new(0.0, 0.0, 1.0));
        let interior_blend = ((lz + 0.4) / 2.0).clamp(0.0, 1.0);

        let jazz_mono = jazz_synth.sample(local_t);
        let foot_mono = foot_synth.sample(local_t, interior_blend);

        // Short clean silence gap between Part A and Part B (`4.82..5.18 s`).
        let section_env = if !is_part_b {
            (local_t / 0.03).min(1.0) * ((4.82 - local_t) / 0.04).clamp(0.0, 1.0)
        } else {
            ((local_t - 0.18) / 0.04).clamp(0.0, 1.0) * ((4.98 - local_t) / 0.04).clamp(0.0, 1.0)
        };

        if !is_part_b {
            // Part A: Naive flat distance-only mono mix (no wall occlusion, no ITD/ILD, no reverb).
            let dist = (jazz_pos - listener.position).length().max(1.0);
            let dry = (jazz_mono / (1.0 + 0.14 * dist) + foot_mono * 0.65) * 0.70 * section_env;
            out_l[n] = dry;
            out_r[n] = dry;
        } else {
            // Part B: Full 3D OBVHS raytraced spatial acoustics + dynamic LPF + ITD/ILD + FDN reverb!
            if n.is_multiple_of(RAYTRACE_STEP) || (n > 0 && ((n - 1) as f32 / SAMPLE_RATE_HZ) < 5.0) {
                jazz_state = scene.evaluate_source(
                    listener,
                    AcousticSourceInput {
                        source_id: 1,
                        position: jazz_pos,
                        gain: 1.25,
                    },
                );
                foot_state = scene.evaluate_source(
                    listener,
                    AcousticSourceInput {
                        source_id: 2,
                        position: Vec3::new(lx + 0.18, 0.12, lz + 0.15),
                        gain: 0.78,
                    },
                );
                if local_t < 0.02 {
                    jazz_dsp.snap_to_state(&jazz_state);
                    foot_dsp.snap_to_state(&foot_state);
                }
            }
            let (jl, jr, jwl, jwr) = jazz_dsp.process_sample(jazz_mono, &jazz_state);
            let (fl, fr, fwl, fwr) = foot_dsp.process_sample(foot_mono, &foot_state);
            let (rl, rr) = fdn_reverb.process_stereo(
                jwl + fwl,
                jwr + fwr,
                foot_state.rt60_eyring_s,
                foot_state.mean_refl_lpf_hz,
            );
            out_l[n] = (jl + fl + rl) * section_env;
            out_r[n] = (jr + fr + rr) * section_env;
        }
    }

    write_normalized_stereo_wav(output_path, &out_l, &out_r, -4.5)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::acoustics_3d::build_plaza_to_tavern_scene;

    #[test]
    fn wav_writer_normalizes_in_target_range_with_zero_clipping() {
        let scene = build_plaza_to_tavern_scene();
        let tmp_dir = std::env::temp_dir();
        let path = tmp_dir.join("slm_acoustic_core_unit_test_walk.wav");
        let (metrics, telemetry) = render_plaza_to_occluded_interior_demo(&scene, &path)
            .expect("wav synthesis should succeed");
        assert_eq!(metrics.sample_rate_hz, 48_000);
        assert_eq!(metrics.channels, 2);
        assert_eq!(metrics.bits_per_sample, 16);
        assert_eq!(metrics.clipped_samples, 0);
        assert!(
            metrics.peak_dbfs >= -6.0 && metrics.peak_dbfs <= -3.0,
            "peak_dbfs {} outside [-6, -3]",
            metrics.peak_dbfs
        );
        assert!(metrics.rms_dbfs > -35.0 && metrics.rms_dbfs < -8.0);
        assert!(telemetry.len() >= 100);
        let _ = std::fs::remove_file(&path);
    }
}
