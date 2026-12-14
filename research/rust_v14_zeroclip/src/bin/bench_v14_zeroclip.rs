use rust_v14_zeroclip::{
    ogc_resolve_layer, solve_twostage_zeroclip_arm_ik, swept_capsule_ccd, CapsuleSdf, Vec3,
};
use std::time::Instant;

fn main() {
    let obstacles = [
        CapsuleSdf {
            a: Vec3::new(-0.14, -0.14, 0.70),
            b: Vec3::new(-0.14, -0.14, 1.30),
            radius: 0.095,
        },
        CapsuleSdf {
            a: Vec3::new(0.0, 0.04, 0.90),
            b: Vec3::new(0.0, 0.04, 1.42),
            radius: 0.135,
        },
    ];

    // 1. Benchmark 100,000 Null-Space Swivel-Angle SDF-IK Arm Solves (single thread!)
    let n_ik = 100_000usize;
    let t0 = Instant::now();
    let mut clr_min_ik = f32::INFINITY;
    let mut swivel_acc = 0.0_f64;
    for i in 0..n_ik {
        let ph = (i as f32) * 0.001;
        let shoulder = Vec3::new(-0.20, 0.0, 1.35);
        let wrist = Vec3::new(0.02 + 0.04 * ph.sin(), -0.34, 1.05 + 0.03 * ph.cos());
        let res = solve_twostage_zeroclip_arm_ik(
            shoulder,
            wrist,
            0.29,
            0.27,
            Vec3::new(-0.45, 0.55, -0.65).norm_or(Vec3::new(0.0, 0.0, -1.0)),
            0.0,
            0.045,
            0.022,
            0.12,
            &obstacles,
        );
        if res.min_clearance_m < clr_min_ik {
            clr_min_ik = res.min_clearance_m;
        }
        swivel_acc += res.swivel_rad as f64;
    }
    let ik_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 2. Benchmark 50,000 SIGGRAPH-2025 OGC Layered Cloth Vertices (4 iterations, single thread!)
    let n_cloth = 50_000usize;
    let mut verts: Vec<Vec3> = (0..n_cloth)
        .map(|i| {
            let ang = std::f32::consts::TAU * (i as f32) / 512.0;
            let z = 0.92 + 0.48 * ((i as f32) / (n_cloth as f32));
            Vec3::new(0.128 * ang.cos(), 0.04 + 0.128 * ang.sin(), z)
        })
        .collect();
    let bubbles = vec![0.006_f32; n_cloth];
    let t1 = Instant::now();
    let (pushed_v, min_cloth_clr) = ogc_resolve_layer(&mut verts, &bubbles, &obstacles[1..2], 0.004, 4);
    let ogc_ms = t1.elapsed().as_secs_f64() * 1000.0;

    // 3. Benchmark 100,000 4x Sub-Frame Swept-Capsule CCD Checks (single thread!)
    let n_ccd = 100_000usize;
    let t2 = Instant::now();
    let mut tunnel_cnt = 0usize;
    for i in 0..n_ccd {
        let off = 0.25 + 0.05 * ((i as f32) * 0.01).sin();
        let (tun, _) = swept_capsule_ccd(
            Vec3::new(off, -0.25, 1.00),
            Vec3::new(off, -0.35, 1.25),
            Vec3::new(off + 0.02, -0.22, 1.02),
            Vec3::new(off + 0.02, -0.32, 1.27),
            0.045,
            &obstacles,
            4,
        );
        if tun {
            tunnel_cnt += 1;
        }
    }
    let ccd_ms = t2.elapsed().as_secs_f64() * 1000.0;

    println!(
        "{{\n  \"swivel_ik_limbs\": {},\n  \"swivel_ik_single_thread_ms\": {:.3},\n  \"swivel_ik_us_per_limb\": {:.3},\n  \"swivel_ik_min_clearance_mm\": {:.2},\n  \"swivel_ik_checksum\": {:.3},\n  \"ogc_cloth_verts\": {},\n  \"ogc_4iter_single_thread_ms\": {:.3},\n  \"ogc_us_per_1k_verts\": {:.3},\n  \"ogc_pushed_verts\": {},\n  \"ogc_min_clearance_mm\": {:.2},\n  \"swept_ccd_limbs\": {},\n  \"swept_ccd_4sub_single_thread_ms\": {:.3},\n  \"swept_ccd_us_per_limb\": {:.4},\n  \"swept_ccd_tunnels\": {}\n}}",
        n_ik,
        ik_ms,
        ik_ms * 1000.0 / n_ik as f64,
        clr_min_ik * 1000.0,
        swivel_acc,
        n_cloth,
        ogc_ms,
        ogc_ms * 1000.0 / (n_cloth as f64 / 1000.0),
        pushed_v,
        min_cloth_clr * 1000.0,
        n_ccd,
        ccd_ms,
        ccd_ms * 1000.0 / n_ccd as f64,
        tunnel_cnt
    );
}
