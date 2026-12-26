//! Pure-CPU Lossless PNG Screenshot & Desktop HUD Rasterizer (`0%` RTX 4090 GPU Contention!)
//! Saves:
//!   - 6 high-resolution 1280x720 cleanroom 3D views (Hero Hall, YouTube t=34s Pool Edge,
//!     GI-OFF ablation, Bodycam-OFF ablation, Vestiaires Flashlight, Crimson Storm Lisp Spec)
//!   - 1 full 1440x860 native egui desktop client screenshot showing viewport + `Camera & light` HUD!

use crate::desktop_ui::{AfterlightApp, configure_style};
use crate::renderer::{CameraLightSettings, CameraState, QualityPreset, render_frame};
use crate::scene::{CAMERA_PRESETS, PiscineScene};
use crate::world_lisp::compile_world_lisp;
use egui::{ColorImage, ImageData, RawInput, Rect, TextureId, epaint::Primitive};
use std::collections::HashMap;
use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

pub fn save_rgba_png(path: &Path, w: usize, h: usize, rgba: &[u8]) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("create png: {e}"))?;
    let mut enc = png::Encoder::new(BufWriter::new(f), w as u32, h as u32);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut wr = enc.write_header().map_err(|e| format!("png hdr: {e}"))?;
    wr.write_image_data(rgba).map_err(|e| format!("png write: {e}"))?;
    Ok(())
}

pub fn render_all_afterlight_shots(
    app: &mut AfterlightApp,
    out_dir: &Path,
) -> Result<Vec<String>, String> {
    std::fs::create_dir_all(out_dir).map_err(|e| format!("mkdir: {e}"))?;
    let mut saved = Vec::new();
    let (w, h) = (1280usize, 720usize);

    let make_cam = |idx: usize| -> CameraState {
        let p = CAMERA_PRESETS[idx];
        CameraState { pos: p.pos, yaw_deg: p.yaw_deg, pitch_deg: p.pitch_deg, fov_deg: p.fov_deg, bob_phase: 0.0, crouch: false }
    };

    // 1. Hero Hall (matches live Afterlight final_step_59.png — GI ON, Shafts ON, Bodycam ON, Reflections ON)
    let cfg = CameraLightSettings {
        quality: QualityPreset::Native,
        ..Default::default()
    };
    let out1 = render_frame(&app.scene, &make_cam(0), &cfg, w, h, true, None);
    let p1 = out_dir.join("shot_01_pool_hall_hero.png");
    save_rgba_png(&p1, w, h, &out1.rgba)?;
    saved.push(p1.to_string_lossy().to_string());

    // 2. YouTube t=34s Pool Edge & Steps + Rusted Handrail + Eye Graffiti
    let out2 = render_frame(&app.scene, &make_cam(1), &cfg, w, h, true, None);
    let p2 = out_dir.join("shot_02_pool_edge_t34s.png");
    save_rgba_png(&p2, w, h, &out2.rgba)?;
    saved.push(p2.to_string_lossy().to_string());

    // 3. Ablation: Bounced Light OFF (proving physical 5-bounce GI lift!)
    let mut cfg_gi_off = cfg.clone();
    cfg_gi_off.bounced_light = false;
    let out3 = render_frame(&app.scene, &make_cam(0), &cfg_gi_off, w, h, true, None);
    let p3 = out_dir.join("shot_03_ablation_gi_off.png");
    save_rgba_png(&p3, w, h, &out3.rgba)?;
    saved.push(p3.to_string_lossy().to_string());

    // 4. Ablation: Bodycam Lens OFF (0.0 -> rectilinear vertical mullions, zero rounded bezel)
    let mut cfg_bc_off = cfg.clone();
    cfg_bc_off.bodycam_lens = 0.0;
    let out4 = render_frame(&app.scene, &make_cam(0), &cfg_bc_off, w, h, true, None);
    let p4 = out_dir.join("shot_04_ablation_bodycam_off.png");
    save_rgba_png(&p4, w, h, &out4.rgba)?;
    saved.push(p4.to_string_lossy().to_string());

    // 5. Vestiaires & Douche Corridor with Flashlight ON + Volumetric Beam + Dust Motes!
    let mut cfg_fl = cfg.clone();
    cfg_fl.flashlight = true;
    cfg_fl.exposure_ev = 0.35;
    let out5 = render_frame(&app.scene, &make_cam(2), &cfg_fl, w, h, true, None);
    let p5 = out_dir.join("shot_05_vestiaires_flashlight.png");
    save_rgba_png(&p5, w, h, &out5.rgba)?;
    saved.push(p5.to_string_lossy().to_string());

    // 6. Zero-Code 2nd Homoiconic Lisp World Spec (`piscine_sunset_storm.lisp`) with live re-baked Fortran 5B-GI!
    if app.lisp_specs.len() > 1
        && let Ok(storm_spec) = compile_world_lisp(&app.lisp_specs[1].1) {
            let storm_scene = PiscineScene::build(storm_spec, true);
            let mut cfg_st = cfg.clone();
            cfg_st.exposure_ev = 0.15;
            let out6 = render_frame(&storm_scene, &make_cam(0), &cfg_st, w, h, true, None);
            let p6 = out_dir.join("shot_06_sunset_storm_lisp.png");
            save_rgba_png(&p6, w, h, &out6.rgba)?;
            saved.push(p6.to_string_lossy().to_string());
        }

    // 7. Ultra-Detail 1920x1080 Full-HD Hero Hall (6-ray Contact AO + 4x Adaptive Edge AA + 72-step shafts!)
    let mut cfg_ultra = cfg.clone();
    cfg_ultra.quality = QualityPreset::Ultra;
    let out_1080 = render_frame(&app.scene, &make_cam(0), &cfg_ultra, 1920, 1080, true, None);
    let p_1080 = out_dir.join("shot_08_hero_ultra_1080p.png");
    save_rgba_png(&p_1080, 1920, 1080, &out_1080.rgba)?;
    saved.push(p_1080.to_string_lossy().to_string());

    // 8. Fine-Grain Macro Detail Inspection Close-Up (Duffel canvas, buoy rope, concrete cracks, coping & slotted grate!)
    let cam_macro = CameraState {
        pos: crate::scene::Vec3::new(-7.65, 1.02, -13.95),
        yaw_deg: 46.0,
        pitch_deg: -24.0,
        fov_deg: 54.0,
        bob_phase: 0.0,
        crouch: false,
    };
    let out_macro = render_frame(&app.scene, &cam_macro, &cfg_ultra, w, h, true, None);
    let p_macro = out_dir.join("shot_09_macro_foreground_detail.png");
    save_rgba_png(&p_macro, w, h, &out_macro.rgba)?;
    saved.push(p_macro.to_string_lossy().to_string());

    // 9. Full Native Desktop Client UI Capture (`1440x860`, pure-CPU egui triangle rasterizer!)
    app.last_render = out1;
    app.dirty = false;
    app.tex = None;
    let p7 = out_dir.join("shot_07_desktop_client_hud.png");
    capture_egui_desktop_cpu(app, &p7, 1440, 860)?;
    saved.push(p7.to_string_lossy().to_string());

    Ok(saved)
}

struct CpuTex { w: usize, h: usize, rgba: Vec<u8> }
impl CpuTex {
    fn from_data(img: &ImageData) -> Self {
        match img {
            ImageData::Color(c) => Self::from_color(c),
            ImageData::Font(f) => {
                let mut rgba = Vec::with_capacity(f.pixels.len() * 4);
                for c in f.srgba_pixels(None) {
                    rgba.extend_from_slice(&c.to_array());
                }
                Self { w: f.size[0], h: f.size[1], rgba }
            }
        }
    }
    fn from_color(c: &ColorImage) -> Self {
        let mut rgba = Vec::with_capacity(c.pixels.len() * 4);
        for p in &c.pixels { rgba.extend_from_slice(&p.to_array()); }
        Self { w: c.size[0], h: c.size[1], rgba }
    }
    fn update_sub(&mut self, pos: [usize; 2], sub: &CpuTex) {
        for y in 0..sub.h {
            let dy = pos[1] + y;
            if dy >= self.h { continue; }
            for x in 0..sub.w {
                let dx = pos[0] + x;
                if dx >= self.w { continue; }
                let si = (y * sub.w + x) * 4;
                let di = (dy * self.w + dx) * 4;
                self.rgba[di..di + 4].copy_from_slice(&sub.rgba[si..si + 4]);
            }
        }
    }
    #[inline]
    fn sample(&self, u: f32, v: f32) -> [f32; 4] {
        let x = (u * self.w as f32 - 0.5).clamp(0.0, (self.w - 1) as f32);
        let y = (v * self.h as f32 - 0.5).clamp(0.0, (self.h - 1) as f32);
        let x0 = x as usize; let y0 = y as usize;
        let x1 = (x0 + 1).min(self.w - 1); let y1 = (y0 + 1).min(self.h - 1);
        let tx = x - x0 as f32; let ty = y - y0 as f32;
        let g = |ix: usize, iy: usize| -> [f32; 4] {
            let i = (iy * self.w + ix) * 4;
            [self.rgba[i] as f32 / 255.0, self.rgba[i+1] as f32 / 255.0, self.rgba[i+2] as f32 / 255.0, self.rgba[i+3] as f32 / 255.0]
        };
        let (c00, c10, c01, c11) = (g(x0, y0), g(x1, y0), g(x0, y1), g(x1, y1));
        let mut o = [0.0_f32; 4];
        for k in 0..4 {
            o[k] = (c00[k] + (c10[k] - c00[k]) * tx) * (1.0 - ty) + (c01[k] + (c11[k] - c01[k]) * tx) * ty;
        }
        o
    }
}

fn capture_egui_desktop_cpu(app: &mut AfterlightApp, out_path: &Path, w: usize, h: usize) -> Result<(), String> {
    let ctx = egui::Context::default();
    configure_style(&ctx);
    let mut textures: HashMap<TextureId, CpuTex> = HashMap::new();
    let mut full = None;
    for _ in 0..2 {
        let raw = RawInput {
            screen_rect: Some(Rect::from_min_size(egui::Pos2::ZERO, egui::Vec2::new(w as f32, h as f32))),
            ..Default::default()
        };
        let out = ctx.run(raw, |c| app.draw_ui(c));
        for (tid, delta) in &out.textures_delta.set {
            let sub = CpuTex::from_data(&delta.image);
            if let Some(pos) = delta.pos {
                if let Some(ex) = textures.get_mut(tid) { ex.update_sub(pos, &sub); }
            } else {
                textures.insert(*tid, sub);
            }
        }
        full = Some(out);
    }
    let prims = ctx.tessellate(full.unwrap().shapes, 1.0);
    let mut fb = vec![0u8; w * h * 4];
    for px in fb.chunks_exact_mut(4) { px[0] = 9; px[1] = 12; px[2] = 18; px[3] = 255; }
    for cp in &prims {
        let clip = cp.clip_rect;
        let cx0 = (clip.min.x.floor() as isize).clamp(0, w as isize) as usize;
        let cy0 = (clip.min.y.floor() as isize).clamp(0, h as isize) as usize;
        let cx1 = (clip.max.x.ceil() as isize).clamp(0, w as isize) as usize;
        let cy1 = (clip.max.y.ceil() as isize).clamp(0, h as isize) as usize;
        if cx0 >= cx1 || cy0 >= cy1 { continue; }
        if let Primitive::Mesh(mesh) = &cp.primitive {
            let tex = textures.get(&mesh.texture_id);
            for tri in mesh.indices.chunks_exact(3) {
                let (v0, v1, v2) = (mesh.vertices[tri[0] as usize], mesh.vertices[tri[1] as usize], mesh.vertices[tri[2] as usize]);
                let min_x = v0.pos.x.min(v1.pos.x).min(v2.pos.x).floor().max(cx0 as f32) as usize;
                let max_x = v0.pos.x.max(v1.pos.x).max(v2.pos.x).ceil().min(cx1 as f32) as usize;
                let min_y = v0.pos.y.min(v1.pos.y).min(v2.pos.y).floor().max(cy0 as f32) as usize;
                let max_y = v0.pos.y.max(v1.pos.y).max(v2.pos.y).ceil().min(cy1 as f32) as usize;
                if min_x >= max_x || min_y >= max_y { continue; }
                let edge = |ax: f32, ay: f32, bx: f32, by: f32, px: f32, py: f32| (px - ax) * (by - ay) - (py - ay) * (bx - ax);
                let area = edge(v0.pos.x, v0.pos.y, v1.pos.x, v1.pos.y, v2.pos.x, v2.pos.y);
                if area.abs() < 1e-5 { continue; }
                let inv_a = 1.0 / area;
                let c0 = [v0.color.r() as f32/255.0, v0.color.g() as f32/255.0, v0.color.b() as f32/255.0, v0.color.a() as f32/255.0];
                let c1 = [v1.color.r() as f32/255.0, v1.color.g() as f32/255.0, v1.color.b() as f32/255.0, v1.color.a() as f32/255.0];
                let c2 = [v2.color.r() as f32/255.0, v2.color.g() as f32/255.0, v2.color.b() as f32/255.0, v2.color.a() as f32/255.0];
                for y in min_y..max_y {
                    let py = y as f32 + 0.5;
                    let row = y * w;
                    for x in min_x..max_x {
                        let px = x as f32 + 0.5;
                        let w0 = edge(v1.pos.x, v1.pos.y, v2.pos.x, v2.pos.y, px, py) * inv_a;
                        let w1 = edge(v2.pos.x, v2.pos.y, v0.pos.x, v0.pos.y, px, py) * inv_a;
                        let w2 = 1.0 - w0 - w1;
                        if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 { continue; }
                        let vr = c0[0]*w0 + c1[0]*w1 + c2[0]*w2;
                        let vg = c0[1]*w0 + c1[1]*w1 + c2[1]*w2;
                        let vb = c0[2]*w0 + c1[2]*w1 + c2[2]*w2;
                        let va = c0[3]*w0 + c1[3]*w1 + c2[3]*w2;
                        let (sr, sg, sb, sa) = if let Some(t) = tex {
                            let tc = t.sample(v0.uv.x*w0 + v1.uv.x*w1 + v2.uv.x*w2, v0.uv.y*w0 + v1.uv.y*w1 + v2.uv.y*w2);
                            (vr*tc[0], vg*tc[1], vb*tc[2], va*tc[3])
                        } else { (vr, vg, vb, va) };
                        if sa <= 1e-4 { continue; }
                        let di = (row + x) * 4;
                        let inv = 1.0 - sa;
                        fb[di] = ((sr + (fb[di] as f32/255.0)*inv).clamp(0.0, 1.0)*255.0) as u8;
                        fb[di+1] = ((sg + (fb[di+1] as f32/255.0)*inv).clamp(0.0, 1.0)*255.0) as u8;
                        fb[di+2] = ((sb + (fb[di+2] as f32/255.0)*inv).clamp(0.0, 1.0)*255.0) as u8;
                        fb[di+3] = 255;
                    }
                }
            }
        }
    }
    save_rgba_png(out_path, w, h, &fb)
}
