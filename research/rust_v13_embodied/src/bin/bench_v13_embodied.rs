use std::thread;
use std::time::Instant;

use rust_v13_embodied::{solve_embodied_citizen_v13, CitizenEmbodiedInput, EmbodimentMode};

fn run_slice(start: usize, end: usize) -> (f32, f32, f32) {
    let mut max_zmp = 0.0_f32;
    let mut min_sole = 1e9_f32;
    let mut min_knee = 180.0_f32;
    let modes = [
        EmbodimentMode::RelaxedWalk,
        EmbodimentMode::SeatedCafe,
        EmbodimentMode::JazzDrummer162Bpm,
        EmbodimentMode::JazzSoloistSway,
    ];
    for i in start..end {
        let inp = CitizenEmbodiedInput {
            time_s: (i % 480) as f32 / 24.0,
            mode: modes[i % 4],
            leg_len_m: 0.84 + (i % 11) as f32 * 0.008,
            heel_pitch_deg: if i % 6 == 0 { 31.5 } else { 6.0 },
            heel_height_mm: if i % 6 == 0 { 95.0 } else { 24.0 },
            stride_len_m: 0.60,
            gaze_target_yaw_deg: ((i % 30) as f32 - 15.0),
            gaze_lead_yaw_deg: ((i % 30) as f32 - 10.0),
        };
        let o = solve_embodied_citizen_v13(&inp);
        max_zmp = max_zmp.max(o.zmp_outside_mm);
        min_sole = min_sole.min(o.sole_min_z_mm);
        min_knee = min_knee.min(o.knee_flex_l_deg).min(o.knee_flex_r_deg);
    }
    (max_zmp, min_sole, min_knee)
}

fn main() {
    let n = 100_000usize;
    let t0 = Instant::now();
    let (z1, s1, k1) = run_slice(0, n);
    let dt1 = t0.elapsed().as_secs_f64() * 1000.0;

    let n_threads = 8usize;
    let chunk = n / n_threads;
    let t1 = Instant::now();
    let mut handles = Vec::with_capacity(n_threads);
    for tid in 0..n_threads {
        let a = tid * chunk;
        let b = if tid + 1 == n_threads { n } else { (tid + 1) * chunk };
        handles.push(thread::spawn(move || run_slice(a, b)));
    }
    let mut z8 = 0.0_f32;
    let mut s8 = 1e9_f32;
    let mut k8 = 180.0_f32;
    for h in handles {
        let (z, s, k) = h.join().unwrap();
        z8 = z8.max(z);
        s8 = s8.min(s);
        k8 = k8.min(k);
    }
    let dt8 = t1.elapsed().as_secs_f64() * 1000.0;
    let json = format!(
        "{{\n  \"citizens_solved\": {},\n  \"single_thread_ms\": {:.3},\n  \"single_thread_us_per_citizen\": {:.3},\n  \"multi_thread_8t_ms\": {:.3},\n  \"multi_thread_8t_us_per_citizen\": {:.3},\n  \"lod0_10k_citizens_8t_ms\": {:.3},\n  \"max_zmp_outside_mm\": {:.3},\n  \"min_sole_z_mm\": {:.3},\n  \"min_knee_deg\": {:.2},\n  \"single_chk\": [{:.3}, {:.3}, {:.2}]\n}}\n",
        n, dt1, dt1 * 1000.0 / n as f64, dt8, dt8 * 1000.0 / n as f64, dt8 * 0.1, z8, s8, k8, z1, s1, k1
    );
    print!("{json}");
    let args: Vec<String> = std::env::args().collect();
    if let Some(pos) = args.iter().position(|a| a == "--out") {
        if let Some(out_p) = args.get(pos + 1) {
            let _ = std::fs::write(out_p, json);
        }
    }
}
