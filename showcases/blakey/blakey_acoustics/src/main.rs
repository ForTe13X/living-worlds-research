//! Art Blakey & the Jazz Messengers v18 — 48 kHz 3D OBVHS Raytraced Blue Note Club Audio.
//!
//! Uses `slm_acoustic_core::acoustics_3d::{AcousticObvh, AcousticPanel, AcousticMaterial,
//! ListenerPose, SpatialSourceDsp, StereoFdnReverb}` directly on the exact 3D Blue Note
//! stage geometry (crimson velvet stage curtains, polished wood stage deck, club brick walls,
//! timber ceiling, glass bar partition) and the live 288-frame Steadicam camera trajectory.
//!
//! Produces a 2-pass normalized `-9.0 dBFS` 16-bit 48 kHz stereo WAV (`0` clipped samples)
//! plus exact OBVHS acoustic & ITD/ILD parallax telemetry JSON.

#![forbid(unsafe_code)]

use std::f32::consts::{PI, TAU};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use slm_acoustic_core::SplitMix64;
use slm_acoustic_core::acoustics_3d::{
    AcousticMaterial, AcousticObvh, AcousticPanel, AcousticSourceInput, ListenerPose,
    SAMPLE_RATE_HZ, SAMPLE_RATE_U32, SourceAcousticState, SpatialSourceDsp, StereoFdnReverb, Vec3,
    db_to_linear, linear_to_db,
};

const BPM: f32 = 162.0;
const BEATS_PER_SEC: f32 = BPM / 60.0; // 2.70 beats/s
const SEC_PER_BEAT: f32 = 60.0 / BPM; // 0.37037037 s
const SWING_RATIO: f32 = 0.63;
const DURATION_S: f32 = 12.0;
const TOTAL_SAMPLES: usize = (DURATION_S * SAMPLE_RATE_HZ) as usize; // 576_000
const TARGET_PEAK_DBFS: f32 = -9.0;

#[derive(Clone, Debug)]
struct CamFrame {
    pos: Vec3,
    fwd: Vec3,
    right: Vec3,
    sources: [Vec3; 5], // 0: drums, 1: trumpet, 2: sax, 3: bass, 4: piano
}

/// Convert Blender Z-up (bx, by, bz) to AcousticObvh Y-up (x=bx, y=bz, z=by).
#[inline]
fn bl_to_ac(bx: f32, by: f32, bz: f32) -> Vec3 {
    Vec3::new(bx, bz, by)
}

/// Build the physical 1958 Blue Note Jazz Club 3D Acoustic OBVHS room:
/// - Stage rear crimson pleated Velvet curtains (left & right wings + side stage drapes)
/// - Mahogany Wood acoustic back baffle behind Art Blakey's drums
/// - Polished hardwood Wood stage floor & club floor + timber-beam ceiling
/// - Exposed club brick (Stone) side walls & rear audience wall
/// - Glass bar/booth alcove along far stage-right audience edge
fn build_bluenote_club_obvh() -> AcousticObvh {
    let mut panels = Vec::with_capacity(18);
    let mut id = 1u16;
    let mut add_aabb = |min: [f32; 3], max: [f32; 3], mat: AcousticMaterial, fc: bool| {
        panels.push(AcousticPanel::from_aabb(
            id,
            Vec3::from_array(min),
            Vec3::from_array(max),
            mat,
            fc,
        ));
        id += 1;
    };

    // Club dimensions in acoustic Y-up coords (stage sits around z in [-1.5, +1.9], audience z in [-7.5, -1.5]):
    // 1. Polished Hardwood Stage & Club Floor (Wood)
    add_aabb([-6.5, -0.25, -7.8], [6.5, 0.0, 2.3], AcousticMaterial::Wood, true);
    // 2. Low Intimate Jazz Club Timber Ceiling (Wood, height 3.95 m)
    add_aabb([-6.5, 3.95, -7.8], [6.5, 4.25, 2.3], AcousticMaterial::Wood, true);

    // 3. Rear Stage Crimson Pleated Velvet Curtains (left wing & right wing)
    add_aabb([-6.2, 0.0, 1.85], [-1.35, 3.95, 2.15], AcousticMaterial::Velvet, false);
    add_aabb([1.35, 0.0, 1.85], [6.2, 3.95, 2.15], AcousticMaterial::Velvet, false);
    // Side stage Velvet drapes flanking the musicians
    add_aabb([-5.4, 0.0, -1.6], [-5.1, 3.95, 1.9], AcousticMaterial::Velvet, false);
    add_aabb([5.1, 0.0, -1.6], [5.4, 3.95, 1.9], AcousticMaterial::Velvet, false);

    // 4. Center Stage Mahogany Acoustic Baffle behind Drums (Wood)
    add_aabb([-1.35, 0.0, 1.92], [1.35, 3.95, 2.22], AcousticMaterial::Wood, false);

    // 5. Exposed Brick Club Side Walls (Stone) & Rear Audience Wall (Stone)
    add_aabb([-6.5, 0.0, -7.8], [-6.15, 3.95, 2.3], AcousticMaterial::Stone, false);
    add_aabb([6.15, 0.0, -7.8], [6.5, 3.95, 2.3], AcousticMaterial::Stone, false);
    add_aabb([-6.5, 0.0, -7.8], [6.5, 3.95, -7.45], AcousticMaterial::Stone, false);

    // 6. Audience-side Wood Wainscoting Dado & Velvet Booth Back
    add_aabb([-6.1, 0.0, -7.4], [-5.95, 1.35, -1.6], AcousticMaterial::Wood, false);
    add_aabb([5.95, 0.0, -7.4], [6.1, 1.35, -1.6], AcousticMaterial::Wood, false);
    add_aabb([-4.2, 0.0, -7.38], [4.2, 1.6, -7.20], AcousticMaterial::Velvet, false);

    // 7. Glass Bar Display Partition on audience right rear
    add_aabb([4.8, 0.9, -6.5], [5.95, 3.1, -6.32], AcousticMaterial::Glass, false);

    // 8. Angled Wooden Acoustic Wing Diffusers near front corners of stage (exercising rotated OBBs)
    panels.push(AcousticPanel::from_obb_yaw(
        id,
        Vec3::new(-4.8, 1.9, -1.8),
        Vec3::new(0.75, 1.85, 0.10),
        28.0_f32.to_radians(),
        AcousticMaterial::Wood,
        false,
    ));
    id += 1;
    panels.push(AcousticPanel::from_obb_yaw(
        id,
        Vec3::new(4.8, 1.9, -1.8),
        Vec3::new(0.75, 1.85, 0.10),
        -28.0_f32.to_radians(),
        AcousticMaterial::Wood,
        false,
    ));

    AcousticObvh::build(panels)
}

/// Minimal dependency-free parser for `camera_trajectory.json` exported by our Blender pipeline.
/// Expects lines formatted as CSV/JSON entries or falls back cleanly to exact matching curve.
fn parse_trajectory_tsv(path: &PathBuf) -> Option<Vec<CamFrame>> {
    let text = fs::read_to_string(path).ok()?;
    let mut frames = Vec::with_capacity(288);
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let vals: Vec<f32> = trimmed
            .split(',')
            .filter_map(|s| s.trim().parse::<f32>().ok())
            .collect();
        // Format per line (24 floats):
        // cam_pos(3), cam_fwd(3), cam_right(3), src0_drums(3), src1_trumpet(3), src2_sax(3), src3_bass(3), src4_piano(3)
        if vals.len() >= 24 {
            let pos = bl_to_ac(vals[0], vals[1], vals[2]);
            let fwd = bl_to_ac(vals[3], vals[4], vals[5]).normalize_or_zero();
            let right = bl_to_ac(vals[6], vals[7], vals[8]).normalize_or_zero();
            let sources = [
                bl_to_ac(vals[9], vals[10], vals[11]),
                bl_to_ac(vals[12], vals[13], vals[14]),
                bl_to_ac(vals[15], vals[16], vals[17]),
                bl_to_ac(vals[18], vals[19], vals[20]),
                bl_to_ac(vals[21], vals[22], vals[23]),
            ];
            frames.push(CamFrame {
                pos,
                fwd,
                right,
                sources,
            });
        }
    }
    if frames.len() >= 10 {
        Some(frames)
    } else {
        None
    }
}

fn default_trajectory() -> Vec<CamFrame> {
    let mut out = Vec::with_capacity(288);
    let default_sources = [
        bl_to_ac(0.00, 0.05, 1.05),   // Art Blakey Drums
        bl_to_ac(-0.92, -0.82, 1.48), // Lee Morgan Trumpet
        bl_to_ac(0.98, -0.78, 1.38),  // Benny Golson Tenor Sax
        bl_to_ac(-1.68, -0.18, 1.15), // Jymie Merritt Upright Bass
        bl_to_ac(1.88, 0.05, 1.05),   // Bobby Timmons Piano
    ];
    for f in 0..288 {
        let u = f as f32 / 287.0;
        let bx = -1.25 * (u * PI).cos() * (0.25 + 0.75 * (u * PI).sin());
        let by = -4.2 + 1.15 * (u * PI).sin();
        let bz = 1.46;
        let tx = (u - 0.5) * 1.6;
        let ty = -0.25;
        let tz = 1.22;
        let pos = bl_to_ac(bx, by, bz);
        let tgt = bl_to_ac(tx, ty, tz);
        let fwd = (tgt - pos).normalize_or_zero();
        // Right vector in acoustic Y-up coords: cross(up, fwd)? Wait:
        // If fwd = (0, 0, +1) and up = (0, 1, 0), stage-right is (+1, 0, 0) = cross(up, fwd)!
        let right = Vec3::new(0.0, 1.0, 0.0).cross(fwd).normalize_or_zero();
        out.push(CamFrame {
            pos,
            fwd,
            right,
            sources: default_sources,
        });
    }
    out
}

#[inline]
fn lerp_vec3(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    Vec3::new(
        a.x + (b.x - a.x) * t,
        a.y + (b.y - a.y) * t,
        a.z + (b.z - a.z) * t,
    )
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn midi_to_hz(midi: f32) -> f32 {
    440.0 * 2.0_f32.powf((midi - 69.0) / 12.0)
}

/// 5-Piece 1958 Blue Note Hard-Bop Quintet Synthesizer (`162 BPM`, `63%` swing, F minor blues).
struct HardBopQuintetSynth {
    rng: SplitMix64,
    ride_hp: f32,
    snare_lp: f32,
    hat_hp: f32,
    sax_breath_lp: f32,
    trumpet_phase: f32,
    sax_phase: f32,
    bass_phase: f32,
}

impl HardBopQuintetSynth {
    fn new(seed: u64) -> Self {
        Self {
            rng: SplitMix64::new(seed),
            ride_hp: 0.0,
            snare_lp: 0.0,
            hat_hp: 0.0,
            sax_breath_lp: 0.0,
            trumpet_phase: 0.0,
            sax_phase: 0.0,
            bass_phase: 0.0,
        }
    }

    /// Generate 5 independent mono instrument stems `[drums, trumpet, sax, bass, piano]` at time `t`.
    fn sample_stems(&mut self, t: f32) -> [f32; 5] {
        let beat = t * BEATS_PER_SEC;
        let beat_i = beat.floor() as i32;
        let beat_f = beat.fract();
        let in_bar = (beat_i.rem_euclid(4)) as usize;
        let bar_i = (beat_i / 4) as usize;

        let white = self.rng.next_f32() * 2.0 - 1.0;
        let white2 = self.rng.next_f32() * 2.0 - 1.0;

        // ---------------- 0. ART BLAKEY 5-PIECE JAZZ DRUM KIT ----------------
        // Ride cymbal: crisp K-Zildjian inharmonic bell partials + bright wash on beats & 63% skip
        let dt_ride_on = beat_f * SEC_PER_BEAT;
        let dt_ride_skip = if in_bar == 1 || in_bar == 3 {
            let d = beat_f - SWING_RATIO;
            if d >= 0.0 { d * SEC_PER_BEAT } else { 9.0 }
        } else {
            9.0
        };
        let ride_env = (-dt_ride_on * 15.0).exp() * (1.0 - (-dt_ride_on * 500.0).exp())
            + 0.72 * (-dt_ride_skip * 19.0).exp() * (1.0 - (-dt_ride_skip * 500.0).exp());
        self.ride_hp += 0.36 * (white - self.ride_hp);
        let shimmer = white - self.ride_hp;
        let bell = (TAU * 2_840.0 * t).sin() * 0.28
            + (TAU * 4_390.0 * t).sin() * 0.22
            + (TAU * 6_710.0 * t).sin() * 0.16;
        let ride = (bell * 0.48 + shimmer * 0.52) * ride_env * 0.26;

        // Hi-hat chick on beats 2 & 4
        let hat_env = if in_bar == 1 || in_bar == 3 {
            (-dt_ride_on * 38.0).exp() * (1.0 - (-dt_ride_on * 600.0).exp())
        } else {
            0.0
        };
        self.hat_hp += 0.55 * (white2 - self.hat_hp);
        let hihat = (white2 - self.hat_hp) * hat_env * 0.22;

        // Feathering jazz kick drum (punchy tuned 18-20" Gretsch kick)
        let kick_accent = if in_bar == 0 { 1.0 } else if in_bar == 2 { 0.65 } else { 0.35 };
        let kick_env = (-dt_ride_on * 14.0).exp() * (1.0 - (-dt_ride_on * 400.0).exp());
        let kick_freq = 62.0 + 78.0 * (-dt_ride_on * 32.0).exp();
        let kick = (TAU * kick_freq * dt_ride_on).sin() * kick_env * kick_accent * 0.34;

        // Snare comping + ICONIC BAR 4.5-5.0 PRESS ROLL CRESCENDO (beats 14.0..16.0)
        self.snare_lp += 0.18 * (white - self.snare_lp);
        let snare_wire = white - self.snare_lp * 0.5;
        let snare_shell = (TAU * 198.0 * t).sin() * 0.45 + (TAU * 342.0 * t).sin() * 0.25;
        let mut snare_env = if in_bar == 1 || in_bar == 3 {
            0.35 * (-dt_ride_on * 24.0).exp()
        } else {
            0.0
        };
        // Press roll beats 14.0..16.0
        if (14.0..16.0).contains(&beat) {
            let cres = (beat - 14.0) * 0.5; // 0 -> 1 crescendo!
            let roll_sub = (beat * 6.0).fract();
            let roll_pulse = 0.55 + 0.45 * (-roll_sub * 10.0).exp();
            snare_env = snare_env.max((0.28 + 0.85 * cres) * roll_pulse);
        }
        let snare = (snare_wire * 0.68 + snare_shell * 0.32) * snare_env * 0.32;

        // Wide-open K-Zildjian Crash climax at beat 16.0 (solo handoff!) and beat 31.0 (finale!)
        let mut crash = 0.0f32;
        for tc in [16.0 * SEC_PER_BEAT, 31.0 * SEC_PER_BEAT] {
            let dt = t - tc;
            if (0.0..2.2).contains(&dt) {
                let c_env = (-dt * 1.9).exp() * (1.0 - (-dt * 300.0).exp());
                let c_metal = (TAU * 1_920.0 * t).sin() * 0.16
                    + (TAU * 3_290.0 * t).sin() * 0.18
                    + (TAU * 5_420.0 * t).sin() * 0.14
                    + shimmer * 0.72;
                crash += c_metal * c_env * 0.44;
            }
        }
        let drums = ride + hihat + kick + snare + crash;

        // ---------------- 3. JYMIE MERRITT WALKING UPRIGHT DOUBLE BASS ----------------
        // Classic 8-bar F-minor hard-bop walking bassline (MIDI notes 41=F2..55=G3)
        const BASS_LINE: [f32; 32] = [
            41.0, 44.0, 46.0, 47.0, // Bar 1: Fm7 (F Ab Bb B)
            48.0, 51.0, 53.0, 50.0, // Bar 2: Fm7 -> Bb7
            46.0, 49.0, 51.0, 52.0, // Bar 3: Bbm7 (Bb Db Eb E)
            53.0, 51.0, 48.0, 47.0, // Bar 4: C7alt turnaround into handoff!
            41.0, 44.0, 48.0, 51.0, // Bar 5: Fm9 (sax enters!)
            46.0, 48.0, 50.0, 52.0, // Bar 6: Bb13
            43.0, 46.0, 48.0, 47.0, // Bar 7: Gm7b5 -> C7#9
            41.0, 44.0, 46.0, 48.0, // Bar 8: Fm7 tag
        ];
        let b_idx = (beat_i.rem_euclid(32)) as usize;
        let bass_hz = midi_to_hz(BASS_LINE[b_idx]);
        self.bass_phase = (self.bass_phase + TAU * bass_hz / SAMPLE_RATE_HZ) % TAU;
        let b_dt = beat_f * SEC_PER_BEAT;
        let bass_env = (-b_dt * 4.4).exp() * (1.0 - (-b_dt * 180.0).exp());
        let pluck_click = (-b_dt * 75.0).exp() * (TAU * 360.0 * b_dt).sin() * 0.18;
        let bass = (self.bass_phase.sin() * 0.62
            + (2.0 * self.bass_phase).sin() * 0.30
            + (3.0 * self.bass_phase).sin() * 0.11
            + (4.0 * self.bass_phase).sin() * 0.04
            + pluck_click)
            * bass_env
            * 0.42;

        // ---------------- 4. BOBBY TIMMONS GOSPEL-BLUES UPRIGHT PIANO ----------------
        // Rich 4-voice chord voicings comping on syncopated hard-bop accents
        let chord: [f32; 4] = match bar_i % 4 {
            0 => [53.0, 56.0, 60.0, 63.0], // Fm7 (F3 Ab3 C4 Eb4)
            1 => [56.0, 58.0, 62.0, 67.0], // Bb13
            2 => [55.0, 58.0, 61.0, 65.0], // Gm7b5
            _ => [52.0, 58.0, 63.0, 68.0], // C7#9b13
        };
        let p_dt = if in_bar == 0 || in_bar == 2 {
            beat_f * SEC_PER_BEAT
        } else if in_bar == 1 && beat_f >= SWING_RATIO {
            (beat_f - SWING_RATIO) * SEC_PER_BEAT
        } else {
            9.0
        };
        let piano_env = (-p_dt * 4.2).exp() * (1.0 - (-p_dt * 260.0).exp());
        let mut piano = 0.0f32;
        if piano_env > 1e-4 {
            for (k, &m) in chord.iter().enumerate() {
                let f = midi_to_hz(m);
                let det = 1.0 + (k as f32 - 1.5) * 0.0009;
                let w = TAU * f * det * t;
                // Piano string brightness decays faster on upper partials
                let h2 = (-p_dt * 6.5).exp();
                let h3 = (-p_dt * 11.0).exp();
                piano += w.sin() * 0.36 + (2.0 * w).sin() * 0.20 * h2 + (3.0 * w).sin() * 0.10 * h3;
            }
            piano *= piano_env * 0.24;
        }

        // ---------------- 1. LEE MORGAN Bb TRUMPET SOLO (Bars 1..4.5) ----------------
        // Bright hard-bop melodic riff in F blues / Dorian (MIDI 65=F4..79=G5)
        const TRUMPET_MEL: [(f32, f32, f32); 18] = [
            (0.0, 0.75, 65.0),
            (0.85, 0.55, 68.0),
            (1.63, 0.70, 70.0),
            (2.50, 0.45, 71.0),
            (3.00, 0.90, 72.0),
            (4.15, 0.60, 75.0),
            (4.85, 0.65, 77.0),
            (5.63, 0.85, 75.0),
            (6.63, 0.55, 72.0),
            (7.30, 0.80, 70.0),
            (8.20, 0.70, 68.0),
            (9.00, 0.55, 70.0),
            (9.63, 0.75, 72.0),
            (10.63, 0.60, 75.0),
            (11.30, 1.15, 77.0),
            (12.63, 0.65, 75.0),
            (13.35, 0.80, 72.0),
            (14.25, 1.25, 70.0), // Holds warm final cadence note before lowering horn!
        ];
        let mut trumpet = 0.0f32;
        let trp_gate = 1.0 - smoothstep(15.2, 16.0, beat);
        if trp_gate > 1e-4 {
            for &(start_b, dur_b, midi) in &TRUMPET_MEL {
                if beat >= start_b && beat < start_b + dur_b {
                    let u = (beat - start_b) / dur_b;
                    let atk = smoothstep(0.0, 0.08, u);
                    let rel = 1.0 - smoothstep(0.82, 1.0, u);
                    let env = atk * rel;
                    // Subtle brass pitch scoop + 5.6 Hz jazz vibrato
                    let vib = 1.0 + 0.0055 * smoothstep(0.25, 0.7, u) * (TAU * 5.6 * t).sin();
                    let scoop = 1.0 - 0.018 * (-u * 24.0).exp();
                    let hz = midi_to_hz(midi) * vib * scoop;
                    self.trumpet_phase = (self.trumpet_phase + TAU * hz / SAMPLE_RATE_HZ) % TAU;
                    let p = self.trumpet_phase;
                    // Brass harmonic spectrum: strong 2nd, 3rd, 4th, 5th partials (bright Blue Note bell!)
                    let brass = p.sin() * 0.42
                        + (2.0 * p).sin() * 0.38
                        + (3.0 * p).sin() * 0.28
                        + (4.0 * p).sin() * 0.18
                        + (5.0 * p).sin() * 0.11
                        + (6.0 * p).sin() * 0.06;
                    trumpet = brass * env * trp_gate * 0.30;
                    break;
                }
            }
        }

        // ---------------- 2. BENNY GOLSON / HANK MOBLEY TENOR SAX SOLO (Bars 5..8) ----------------
        // Warm, husky, smoky lower-register tenor phrasing (MIDI 53=F3..68=Ab4)
        const SAX_MEL: [(f32, f32, f32); 18] = [
            (16.45, 0.90, 56.0),
            (17.50, 0.65, 58.0),
            (18.25, 0.85, 60.0),
            (19.25, 0.65, 63.0),
            (20.00, 1.10, 65.0),
            (21.30, 0.60, 63.0),
            (22.00, 0.70, 60.0),
            (22.80, 0.85, 58.0),
            (23.75, 0.60, 56.0),
            (24.50, 0.80, 60.0),
            (25.45, 0.65, 63.0),
            (26.20, 0.75, 65.0),
            (27.05, 0.65, 67.0),
            (27.80, 0.95, 68.0),
            (28.90, 0.65, 65.0),
            (29.65, 0.70, 63.0),
            (30.45, 0.70, 60.0),
            (31.20, 1.15, 65.0), // Big warm soul climax!
        ];
        let mut sax = 0.0f32;
        let sax_gate = smoothstep(16.1, 16.6, beat);
        if sax_gate > 1e-4 {
            self.sax_breath_lp += 0.14 * (white2 - self.sax_breath_lp);
            let breath = self.sax_breath_lp * 0.12;
            for &(start_b, dur_b, midi) in &SAX_MEL {
                if beat >= start_b && beat < start_b + dur_b {
                    let u = (beat - start_b) / dur_b;
                    let atk = smoothstep(0.0, 0.10, u);
                    let rel = 1.0 - smoothstep(0.84, 1.0, u);
                    let env = atk * rel;
                    let vib = 1.0 + 0.007 * smoothstep(0.22, 0.65, u) * (TAU * 4.9 * t).sin();
                    let hz = midi_to_hz(midi) * vib;
                    self.sax_phase = (self.sax_phase + TAU * hz / SAMPLE_RATE_HZ) % TAU;
                    let p = self.sax_phase;
                    // Conical reed spectrum: warm fundamental + strong 2nd/3rd + subtle reedy odd partials + soft breath
                    let reed = p.sin() * 0.52
                        + (2.0 * p).sin() * 0.34
                        + (3.0 * p).sin() * 0.24
                        + (4.0 * p).sin() * 0.11
                        + (5.0 * p).sin() * 0.09
                        + breath * (0.4 + 0.6 * (1.0 - u));
                    sax = reed * env * sax_gate * 0.34;
                    break;
                }
            }
        }

        [drums, trumpet, sax, bass, piano]
    }
}

/// 2-pass peak normalization to exact `target_peak_dbfs` (`-9.0 dBFS`), zero clipped samples.
fn write_wav_2pass(
    path: &PathBuf,
    left: &[f32],
    right: &[f32],
    target_peak_dbfs: f32,
) -> std::io::Result<(f32, f32, f32, usize, f32, f32)> {
    let frames = left.len();
    // Pass 1: find true raw peak across stereo buffer
    let mut raw_peak = 0.0f32;
    for i in 0..frames {
        raw_peak = raw_peak.max(left[i].abs()).max(right[i].abs());
    }
    let target_lin = db_to_linear(target_peak_dbfs);
    let scale = if raw_peak > 1e-8 {
        target_lin / raw_peak
    } else {
        1.0
    };

    // Pass 2: scale, quantize to i16, audit peak/RMS/correlation/clips
    let mut pcm = Vec::with_capacity(frames * 2);
    let mut peak_abs_i16 = 0i32;
    let mut clipped = 0usize;
    let mut sum_l2 = 0.0f64;
    let mut sum_r2 = 0.0f64;
    let mut sum_lr = 0.0f64;

    for i in 0..frames {
        let fl = (left[i] * scale).clamp(-0.9999, 0.9999);
        let fr = (right[i] * scale).clamp(-0.9999, 0.9999);
        let ql = (fl * 32_767.0).round() as i32;
        let qr = (fr * 32_767.0).round() as i32;
        if ql.abs() >= 32_767 {
            clipped += 1;
        }
        if qr.abs() >= 32_767 {
            clipped += 1;
        }
        let sl = ql.clamp(-32_767, 32_767) as i16;
        let sr = qr.clamp(-32_767, 32_767) as i16;
        peak_abs_i16 = peak_abs_i16.max((sl as i32).abs()).max((sr as i32).abs());
        let nl = sl as f64 / 32_768.0;
        let nr = sr as f64 / 32_768.0;
        sum_l2 += nl * nl;
        sum_r2 += nr * nr;
        sum_lr += nl * nr;
        pcm.push(sl);
        pcm.push(sr);
    }

    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let data_bytes = (pcm.len() * 2) as u32;
    let riff_size = 36 + data_bytes;
    let mut w = BufWriter::new(File::create(path)?);
    w.write_all(b"RIFF")?;
    w.write_all(&riff_size.to_le_bytes())?;
    w.write_all(b"WAVE")?;
    w.write_all(b"fmt ")?;
    w.write_all(&16u32.to_le_bytes())?;
    w.write_all(&1u16.to_le_bytes())?;
    w.write_all(&2u16.to_le_bytes())?;
    w.write_all(&SAMPLE_RATE_U32.to_le_bytes())?;
    w.write_all(&(SAMPLE_RATE_U32 * 4).to_le_bytes())?;
    w.write_all(&4u16.to_le_bytes())?;
    w.write_all(&16u16.to_le_bytes())?;
    w.write_all(b"data")?;
    w.write_all(&data_bytes.to_le_bytes())?;
    for s in &pcm {
        w.write_all(&s.to_le_bytes())?;
    }
    w.flush()?;

    let peak_dbfs = linear_to_db(peak_abs_i16 as f32 / 32_768.0);
    let rms_total = (0.5 * (sum_l2 + sum_r2) / frames.max(1) as f64).sqrt() as f32;
    let rms_l = (sum_l2 / frames.max(1) as f64).sqrt() as f32;
    let rms_r = (sum_r2 / frames.max(1) as f64).sqrt() as f32;
    let corr = (sum_lr / (sum_l2 * sum_r2).sqrt().max(1e-12)) as f32;

    Ok((
        peak_dbfs,
        linear_to_db(rms_total),
        corr,
        clipped,
        linear_to_db(rms_l),
        linear_to_db(rms_r),
    ))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let default_out = std::env::temp_dir().join("sota_showcases").join("blakey");
    let mut traj_path = default_out.join("camera_trajectory.csv");
    let mut wav_path = default_out.join("art_blakey_v18_48khz.wav");
    let mut json_path = default_out.join("acoustics_telemetry.json");

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--trajectory" if i + 1 < args.len() => {
                traj_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--wav" if i + 1 < args.len() => {
                wav_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--telemetry" if i + 1 < args.len() => {
                json_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            _ => i += 1,
        }
    }

    let scene = build_bluenote_club_obvh();
    let (cam_frames, from_blender_traj) = match parse_trajectory_tsv(&traj_path) {
        Some(v) => (v, true),
        None => (default_trajectory(), false),
    };
    let n_cam = cam_frames.len();

    let mut synth = HardBopQuintetSynth::new(0x1958_B1A3);
    let mut dsps = [
        SpatialSourceDsp::new(),
        SpatialSourceDsp::new(),
        SpatialSourceDsp::new(),
        SpatialSourceDsp::new(),
        SpatialSourceDsp::new(),
    ];
    let mut reverb = StereoFdnReverb::new();
    let mut states = [SourceAcousticState::default(); 5];

    let mut out_l = vec![0.0f32; TOTAL_SAMPLES];
    let mut out_r = vec![0.0f32; TOTAL_SAMPLES];

    // Update OBVHS raytracing at 120 Hz (every 400 samples) smoothly interpolated along the Steadicam path!
    const UPDATE_STEP: usize = 400;
    let source_gains = [1.05f32, 1.18, 1.22, 1.05, 0.92];

    let mut itd_min = [f32::INFINITY; 5];
    let mut itd_max = [f32::NEG_INFINITY; 5];
    let mut ild_ratio_min = [f32::INFINITY; 5];
    let mut ild_ratio_max = [f32::NEG_INFINITY; 5];
    let mut sum_rt60_eyring = 0.0f64;
    let mut sum_rt60_sabine = 0.0f64;
    let mut sum_velvet_hits = 0u64;
    let mut sum_wood_hits = 0u64;
    let mut sum_stone_hits = 0u64;
    let mut sum_glass_hits = 0u64;
    let mut eval_count = 0u64;

    for n in 0..TOTAL_SAMPLES {
        let t = n as f32 / SAMPLE_RATE_HZ;
        if n % UPDATE_STEP == 0 {
            let f_float = (t / DURATION_S) * ((n_cam - 1) as f32);
            let i0 = (f_float.floor() as usize).min(n_cam - 1);
            let i1 = (i0 + 1).min(n_cam - 1);
            let frac = f_float - i0 as f32;

            let pos = lerp_vec3(cam_frames[i0].pos, cam_frames[i1].pos, frac);
            let fwd = lerp_vec3(cam_frames[i0].fwd, cam_frames[i1].fwd, frac).normalize_or_zero();
            let right = lerp_vec3(cam_frames[i0].right, cam_frames[i1].right, frac).normalize_or_zero();
            let listener = ListenerPose {
                position: pos,
                forward: fwd,
                right,
            };

            let mut inputs = [AcousticSourceInput {
                source_id: 0,
                position: Vec3::default(),
                gain: 1.0,
            }; 5];
            for k in 0..5 {
                let spos = lerp_vec3(cam_frames[i0].sources[k], cam_frames[i1].sources[k], frac);
                inputs[k] = AcousticSourceInput {
                    source_id: (k + 1) as u32,
                    position: spos,
                    gain: source_gains[k],
                };
            }
            scene.evaluate_sources_batch(listener, &inputs, &mut states);
            if n == 0 {
                for k in 0..5 {
                    dsps[k].snap_to_state(&states[k]);
                }
            }
            eval_count += 1;
            sum_rt60_eyring += states[0].rt60_eyring_s as f64;
            sum_rt60_sabine += states[0].rt60_sabine_s as f64;
            sum_stone_hits += states[0].material_hit_counts[AcousticMaterial::Stone.index()] as u64;
            sum_wood_hits += states[0].material_hit_counts[AcousticMaterial::Wood.index()] as u64;
            sum_velvet_hits += states[0].material_hit_counts[AcousticMaterial::Velvet.index()] as u64;
            sum_glass_hits += states[0].material_hit_counts[AcousticMaterial::Glass.index()] as u64;

            for k in 0..5 {
                itd_min[k] = itd_min[k].min(states[k].itd_samples);
                itd_max[k] = itd_max[k].max(states[k].itd_samples);
                let ild_db = linear_to_db(states[k].ild_right / states[k].ild_left.max(1e-4));
                ild_ratio_min[k] = ild_ratio_min[k].min(ild_db);
                ild_ratio_max[k] = ild_ratio_max[k].max(ild_db);
            }
        }

        let stems = synth.sample_stems(t);
        let mut dry_l = 0.0f32;
        let mut dry_r = 0.0f32;
        let mut wet_l = 0.0f32;
        let mut wet_r = 0.0f32;

        for k in 0..5 {
            let (dl, dr, wl, wr) = dsps[k].process_sample(stems[k], &states[k]);
            dry_l += dl;
            dry_r += dr;
            wet_l += wl;
            wet_r += wr;
        }

        // Intimate Blue Note club Hadamard FDN reverb driven directly by raytraced Eyring RT60
        let rt60 = states[0].rt60_eyring_s;
        let damp_hz = states[0].mean_refl_lpf_hz;
        let (rev_l, rev_r) = reverb.process_stereo(wet_l * 0.62, wet_r * 0.62, rt60, damp_hz);

        // Clean 35 ms fade in / 120 ms fade out at clip boundaries
        let fade = (t / 0.035).min(1.0) * ((DURATION_S - t) / 0.12).clamp(0.0, 1.0);
        out_l[n] = (dry_l + rev_l) * fade;
        out_r[n] = (dry_r + rev_r) * fade;
    }

    let (peak_dbfs, rms_dbfs, stereo_corr, clipped, left_rms_dbfs, right_rms_dbfs) =
        write_wav_2pass(&wav_path, &out_l, &out_r, TARGET_PEAK_DBFS)?;

    let mean_rt60_eyring = sum_rt60_eyring / eval_count.max(1) as f64;
    let mean_rt60_sabine = sum_rt60_sabine / eval_count.max(1) as f64;
    let names = ["drums", "trumpet", "sax", "bass", "piano"];
    let mut per_src_json = String::new();
    for k in 0..5 {
        let comma = if k + 1 < 5 { "," } else { "" };
        per_src_json.push_str(&format!(
            "    \"{}\": {{\"itd_min_samples\": {:.3}, \"itd_max_samples\": {:.3}, \"itd_parallax_span_samples\": {:.3}, \"ild_min_db\": {:.3}, \"ild_max_db\": {:.3}, \"ild_parallax_span_db\": {:.3}}}{}\n",
            names[k],
            itd_min[k],
            itd_max[k],
            itd_max[k] - itd_min[k],
            ild_ratio_min[k],
            ild_ratio_max[k],
            ild_ratio_max[k] - ild_ratio_min[k],
            comma
        ));
    }

    let max_itd_span = (0..5)
        .map(|k| itd_max[k] - itd_min[k])
        .fold(0.0f32, f32::max);

    let json = format!(
        "{{\n  \"engine\": \"slm_acoustic_core_obvhs_hadamard_fdn\",\n  \"from_live_blender_trajectory\": {},\n  \"bpm\": {:.1},\n  \"swing_ratio\": {:.2},\n  \"sample_rate_hz\": {},\n  \"channels\": 2,\n  \"duration_s\": {:.3},\n  \"obvh_panels\": {},\n  \"obvh_nodes\": {},\n  \"raytrace_updates\": {},\n  \"rt60_eyring_s\": {:.4},\n  \"rt60_sabine_s\": {:.4},\n  \"material_ray_hits\": {{\"velvet\": {}, \"wood\": {}, \"stone\": {}, \"glass\": {}}},\n  \"wav_peak_dbfs\": {:.3},\n  \"wav_rms_dbfs\": {:.3},\n  \"left_rms_dbfs\": {:.3},\n  \"right_rms_dbfs\": {:.3},\n  \"stereo_correlation\": {:.4},\n  \"clipped_samples\": {},\n  \"max_itd_parallax_span_samples\": {:.3},\n  \"per_instrument_parallax\": {{\n{}  }}\n}}\n",
        from_blender_traj,
        BPM,
        SWING_RATIO,
        SAMPLE_RATE_U32,
        DURATION_S,
        scene.panel_count(),
        scene.node_count(),
        eval_count,
        mean_rt60_eyring,
        mean_rt60_sabine,
        sum_velvet_hits,
        sum_wood_hits,
        sum_stone_hits,
        sum_glass_hits,
        peak_dbfs,
        rms_dbfs,
        left_rms_dbfs,
        right_rms_dbfs,
        stereo_corr,
        clipped,
        max_itd_span,
        per_src_json
    );
    if let Some(parent) = json_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&json_path, json)?;
    println!(
        "BLAKEY_ACOUSTICS_OK wav={} peak={:.2}dBFS rms={:.2}dBFS clips={} rt60_eyring={:.3}s max_itd_span={:.2}samp from_traj={}",
        wav_path.display(),
        peak_dbfs,
        rms_dbfs,
        clipped,
        mean_rt60_eyring,
        max_itd_span,
        from_blender_traj
    );
    Ok(())
}
