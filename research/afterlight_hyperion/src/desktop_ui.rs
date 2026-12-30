//! AFTERLIGHT-HYPERION — Native Multi-Platform Desktop Client (`eframe`/`egui`)
//! Exact cleanroom recreation of AFTERLIGHT's translucent `Camera & light` control overlay
//! over the live 4-language 3D Piscine des Ormes viewport + collapsible Polyglot & Lisp REPL drawer.

use crate::bench_qa::{AfterlightQaMetrics, load_lisp_spec_files};
use crate::renderer::{CameraLightSettings, CameraState, QualityPreset, RenderOutput, render_frame};
use crate::scene::{CAMERA_PRESETS, PiscineScene};
use crate::world_lisp::compile_world_lisp;
use egui::{Align, Color32, ColorImage, CornerRadius, FontFamily, Layout, RichText, Stroke, TextureHandle, TextureOptions, Vec2};
use std::sync::Arc;

const BG_DARK: Color32 = Color32::from_rgb(9, 12, 18);
const BG_GLASS: Color32 = Color32::from_rgba_premultiplied(12, 15, 22, 228);
const BORDER_GLASS: Color32 = Color32::from_rgb(48, 58, 76);
const TXT_MAIN: Color32 = Color32::from_rgb(238, 242, 248);
const TXT_DIM: Color32 = Color32::from_rgb(142, 154, 174);
const ACC_GOLD: Color32 = Color32::from_rgb(245, 186, 86);
const ACC_CYAN: Color32 = Color32::from_rgb(56, 189, 248);
const ACC_EMERALD: Color32 = Color32::from_rgb(52, 211, 153);
const ACC_VIOLET: Color32 = Color32::from_rgb(167, 139, 250);

fn system_font_dir() -> Option<std::path::PathBuf> {
    std::env::var_os("WINDIR")
        .or_else(|| std::env::var_os("SystemRoot"))
        .map(|root| std::path::PathBuf::from(root).join("Fonts"))
}

pub fn configure_style(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    if let Some(font_dir) = system_font_dir() {
        if let Ok(b) = std::fs::read(font_dir.join("segoeui.ttf")) {
            fonts.font_data.insert("sys_sans".into(), Arc::new(egui::FontData::from_owned(b)));
            fonts.families.entry(FontFamily::Proportional).or_default().insert(0, "sys_sans".into());
        }
        if let Ok(b) = std::fs::read(font_dir.join("consola.ttf")) {
            fonts.font_data.insert("sys_mono".into(), Arc::new(egui::FontData::from_owned(b)));
            fonts.families.entry(FontFamily::Monospace).or_default().insert(0, "sys_mono".into());
        }
    }
    ctx.set_fonts(fonts);

    let mut vis = egui::Visuals::dark();
    vis.window_fill = BG_DARK;
    vis.panel_fill = BG_DARK;
    ctx.set_visuals(vis);
}

pub struct AfterlightApp {
    pub scene: PiscineScene,
    pub metrics: AfterlightQaMetrics,
    pub cam: CameraState,
    pub preset_idx: usize,
    pub cfg: CameraLightSettings,
    pub show_panel: bool,
    pub show_lisp_drawer: bool,
    pub lisp_specs: Vec<(String, String)>,
    pub active_spec_idx: usize,
    pub lisp_editor: String,
    pub lisp_status: String,
    pub last_render: RenderOutput,
    pub tex: Option<TextureHandle>,
    pub dirty: bool,
}

impl AfterlightApp {
    pub fn new(scene: PiscineScene, metrics: AfterlightQaMetrics) -> Self {
        let p0 = CAMERA_PRESETS[0];
        let cam = CameraState {
            pos: p0.pos,
            yaw_deg: p0.yaw_deg,
            pitch_deg: p0.pitch_deg,
            fov_deg: p0.fov_deg,
            bob_phase: 0.0,
            crouch: false,
        };
        let cfg = CameraLightSettings::default();
        let lisp_specs = load_lisp_spec_files();
        let lisp_editor = lisp_specs[0].1.clone();
        let last_render = render_frame(&scene, &cam, &cfg, 768, 432, true, None);
        Self {
            scene,
            metrics,
            cam,
            preset_idx: 0,
            cfg,
            show_panel: true,
            show_lisp_drawer: false,
            lisp_specs,
            active_spec_idx: 0,
            lisp_editor,
            lisp_status: "VERIFIED · Fortran 2018 5-Bounce GI Active".into(),
            last_render,
            tex: None,
            dirty: true,
        }
    }

    pub fn rerender_viewport(&mut self, w: usize, h: usize) {
        self.last_render = render_frame(&self.scene, &self.cam, &self.cfg, w, h, true, None);
        self.dirty = false;
    }

    pub fn draw_ui(&mut self, ctx: &egui::Context) {
        // Keyboard navigation (WASD + Arrows + F flashlight + G bounced light + Esc pause)
        ctx.input(|i| {
            let mut moved = false;
            let spd = if i.modifiers.shift { 0.35 } else { 0.16 };
            let (_, fwd, right, _) = self.cam.basis(0.0);
            let flat_f = crate::scene::Vec3::new(fwd.x, 0.0, fwd.z).norm();
            if i.key_down(egui::Key::W) { self.cam.pos = self.cam.pos.add(flat_f.mul(spd)); moved = true; }
            if i.key_down(egui::Key::S) { self.cam.pos = self.cam.pos.sub(flat_f.mul(spd)); moved = true; }
            if i.key_down(egui::Key::D) { self.cam.pos = self.cam.pos.add(right.mul(spd)); moved = true; }
            if i.key_down(egui::Key::A) { self.cam.pos = self.cam.pos.sub(right.mul(spd)); moved = true; }
            if i.key_down(egui::Key::ArrowLeft) { self.cam.yaw_deg -= 2.5; moved = true; }
            if i.key_down(egui::Key::ArrowRight) { self.cam.yaw_deg += 2.5; moved = true; }
            if i.key_down(egui::Key::ArrowUp) { self.cam.pitch_deg = (self.cam.pitch_deg + 2.0).clamp(-45.0, 45.0); moved = true; }
            if i.key_down(egui::Key::ArrowDown) { self.cam.pitch_deg = (self.cam.pitch_deg - 2.0).clamp(-45.0, 45.0); moved = true; }
            if i.key_pressed(egui::Key::F) { self.cfg.flashlight = !self.cfg.flashlight; self.dirty = true; }
            if i.key_pressed(egui::Key::G) { self.cfg.bounced_light = !self.cfg.bounced_light; self.dirty = true; }
            if i.key_pressed(egui::Key::C) { self.cam.crouch = !self.cam.crouch; self.dirty = true; }
            if i.key_pressed(egui::Key::Escape) { self.show_panel = !self.show_panel; }
            if moved {
                self.cam.bob_phase += 0.45;
                self.cam.pos.x = self.cam.pos.x.clamp(-10.8, 13.8);
                self.cam.pos.z = self.cam.pos.z.clamp(-15.8, 15.6);
                self.dirty = true;
            }
        });

        if self.dirty {
            let (rw, rh) = match self.cfg.quality {
                QualityPreset::Performance => (480, 270),
                QualityPreset::Balanced => (640, 360),
                QualityPreset::Native => (768, 432),
                QualityPreset::Ultra => (960, 540),
            };
            self.rerender_viewport(rw, rh);
            self.tex = None;
        }

        if self.tex.is_none() {
            let img = ColorImage::from_rgba_unmultiplied(
                [self.last_render.width, self.last_render.height],
                &self.last_render.rgba,
            );
            self.tex = Some(ctx.load_texture("afterlight_vp", img, TextureOptions::LINEAR));
        }

        // Top minimal telemetry header (crisp unclipped pills!)
        egui::TopBottomPanel::top("al_top_bar")
            .frame(egui::Frame::new().fill(Color32::from_rgb(10, 13, 20)).inner_margin(egui::Margin::symmetric(14, 8)))
            .exact_height(42.0)
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.label(RichText::new("AFTERLIGHT · HYPERION").strong().size(14.0).color(ACC_GOLD));
                    ui.label(RichText::new(format!("  {}  ", self.scene.spec.title)).size(12.0).color(TXT_MAIN));
                    ui.add_space(10.0);
                    let badge = |ui: &mut egui::Ui, txt: &str, col: Color32| {
                        egui::Frame::new()
                            .fill(Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 28))
                            .stroke(Stroke::new(1.0_f32, col))
                            .corner_radius(CornerRadius::same(5))
                            .inner_margin(egui::Margin::symmetric(8, 3))
                            .show(ui, |ui| {
                                ui.label(RichText::new(txt).monospace().strong().size(10.4).color(col));
                            });
                    };
                    badge(ui, &format!("AVX-512F {:.1}x", self.metrics.postfx_avx512_speedup_vs_scalar), ACC_CYAN);
                    badge(ui, &format!("FORTRAN 5B-GI {:.1} ms", self.scene.gi_stats.radiosity_ms + self.scene.gi_stats.probes_ms), ACC_EMERALD);
                    badge(ui, &format!("LISP WORLD ({} macros)", self.scene.spec.macro_expansions), ACC_VIOLET);
                    badge(ui, &format!("4-CRITIC {:.2}/10", self.metrics.mean_4critic), ACC_GOLD);
                });
            });

        // Right translucent `AFTERLIGHT — Camera & light` Control Panel (exact match to dissected demo!)
        if self.show_panel {
            egui::SidePanel::right("al_camera_light")
                .exact_width(316.0)
                .frame(
                    egui::Frame::new()
                        .fill(BG_GLASS)
                        .stroke(Stroke::new(1.0_f32, BORDER_GLASS))
                        .inner_margin(egui::Margin::same(14)),
                )
                .show(ctx, |ui| {
                    ui.vertical(|ui| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("AFTERLIGHT").monospace().strong().size(11.0).color(ACC_GOLD));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                let fps = 1000.0 / (self.last_render.render_ms + self.last_render.postfx_ms).max(0.1);
                                ui.label(RichText::new(format!("{fps:.1} FPS (0% GPU)")).monospace().size(10.2).color(ACC_EMERALD));
                            });
                        });
                        ui.label(RichText::new("Camera & light").strong().size(17.5).color(TXT_MAIN));
                        ui.add_space(6.0);

                        // Starting Point Zone Switcher
                        ui.label(RichText::new("STARTING POINT").size(10.0).strong().color(TXT_DIM));
                        egui::ComboBox::from_id_salt("al_zone_cb")
                            .width(ui.available_width())
                            .selected_text(CAMERA_PRESETS[self.preset_idx].name)
                            .show_ui(ui, |ui| {
                                for (i, p) in CAMERA_PRESETS.iter().enumerate() {
                                    if ui.selectable_value(&mut self.preset_idx, i, p.name).clicked() {
                                        self.cam.pos = p.pos;
                                        self.cam.yaw_deg = p.yaw_deg;
                                        self.cam.pitch_deg = p.pitch_deg;
                                        self.cam.fov_deg = p.fov_deg;
                                        self.cfg.flashlight = i == 2;
                                        self.dirty = true;
                                    }
                                }
                            });
                        ui.add_space(6.0);

                        // Sliders (exact Afterlight order!)
                        let mut changed = false;
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Exposure").size(11.5).color(TXT_MAIN));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.label(RichText::new(format!("{:+.1} EV", self.cfg.exposure_ev)).monospace().size(11.0).color(ACC_GOLD));
                            });
                        });
                        changed |= ui.add(egui::Slider::new(&mut self.cfg.exposure_ev, -2.0..=2.0).show_value(false)).changed();

                        ui.label(RichText::new(format!("Bodycam lens  ({:.2})", self.cfg.bodycam_lens)).size(11.5).color(TXT_MAIN));
                        changed |= ui.add(egui::Slider::new(&mut self.cfg.bodycam_lens, 0.0..=1.0).show_value(false)).changed();

                        ui.label(RichText::new(format!("Body movement  ({:.2})", self.cfg.body_movement)).size(11.5).color(TXT_MAIN));
                        changed |= ui.add(egui::Slider::new(&mut self.cfg.body_movement, 0.0..=1.0).show_value(false)).changed();

                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Quality").size(11.5).color(TXT_MAIN));
                            for q in [QualityPreset::Performance, QualityPreset::Balanced, QualityPreset::Native, QualityPreset::Ultra] {
                                let sel = self.cfg.quality == q;
                                let b = egui::Button::new(RichText::new(match q {
                                    QualityPreset::Performance => "Perf",
                                    QualityPreset::Balanced => "Bal",
                                    QualityPreset::Native => "Native",
                                    QualityPreset::Ultra => "Ultra",
                                }).size(10.0).color(if sel { BG_DARK } else { TXT_MAIN }))
                                    .fill(if sel { ACC_GOLD } else { Color32::from_rgb(24, 30, 42) });
                                if ui.add(b).clicked() {
                                    self.cfg.quality = q;
                                    changed = true;
                                }
                            }
                        });

                        ui.label(RichText::new(format!("Sharpness  ({:.2})", self.cfg.sharpness)).size(11.5).color(TXT_MAIN));
                        changed |= ui.add(egui::Slider::new(&mut self.cfg.sharpness, 0.0..=1.5).show_value(false)).changed();

                        ui.add_space(6.0);
                        ui.separator();
                        ui.add_space(4.0);

                        // Exact 6 Afterlight Toggle Checkboxes!
                        changed |= ui.checkbox(&mut self.cfg.flashlight, "Flashlight  (F)").changed();
                        changed |= ui.checkbox(&mut self.cfg.bounced_light, "Bounced light  (G — Fortran 5B-GI)").changed();
                        changed |= ui.checkbox(&mut self.cfg.light_shafts, "Light shafts  (Volumetric God Rays)").changed();
                        changed |= ui.checkbox(&mut self.cfg.reflections, "Reflections  (Raytraced Puddles)").changed();
                        let _ = ui.checkbox(&mut self.cfg.sound_enabled, "Sound  (Procedural Hall Reverb)");
                        changed |= ui.checkbox(&mut self.cfg.hdr_output, "HDR output  (Narkowicz ACES + Bloom)").changed();

                        if changed {
                            self.dirty = true;
                        }

                        ui.add_space(8.0);
                        ui.separator();
                        ui.add_space(6.0);

                        // Live Lisp World Spec Switcher (re-bakes Fortran 5-bounce GI in milliseconds!)
                        ui.label(RichText::new("WORLD = f(AFTERLIGHT-LISP SPEC)").size(10.0).strong().color(ACC_VIOLET));
                        ui.horizontal(|ui| {
                            for (i, (fname, _)) in self.lisp_specs.iter().enumerate() {
                                let sel = i == self.active_spec_idx;
                                let short = if fname.contains("storm") { "Crimson Storm" } else { "Golden Hour" };
                                let b = egui::Button::new(RichText::new(short).size(10.5).color(if sel { BG_DARK } else { TXT_MAIN }))
                                    .fill(if sel { ACC_VIOLET } else { Color32::from_rgb(24, 30, 42) });
                                if ui.add(b).clicked() {
                                    self.active_spec_idx = i;
                                    self.lisp_editor = self.lisp_specs[i].1.clone();
                                    if let Ok(sp) = compile_world_lisp(&self.lisp_editor) {
                                        self.scene = PiscineScene::build(sp, true);
                                        self.lisp_status = format!("Re-baked Fortran 5B-GI in {:.1} ms!", self.scene.gi_stats.radiosity_ms + self.scene.gi_stats.probes_ms);
                                        self.dirty = true;
                                    }
                                }
                            }
                        });
                        ui.label(RichText::new(&self.lisp_status).monospace().size(9.8).color(ACC_EMERALD));

                        ui.add_space(8.0);
                        ui.separator();
                        ui.add_space(4.0);

                        // Diagnostic Footer matching live Afterlight
                        ui.label(
                            RichText::new(format!(
                                "{} x {} · {} · {} · GI Lift {:.1}x",
                                self.last_render.width,
                                self.last_render.height,
                                self.cfg.quality.label(),
                                if self.cfg.hdr_output { "HDR ACES" } else { "SDR" },
                                self.metrics.gi_shadow_lift_ratio,
                            ))
                            .monospace()
                            .size(9.8)
                            .color(ACC_CYAN),
                        );
                        ui.label(
                            RichText::new("WASD to walk · Arrows to look · Shift hurry\nC crouch · F flashlight · G bounced light · Esc")
                                .size(9.8)
                                .color(TXT_DIM),
                        );
                    });
                });
        }

        // Full-bleed live 3D Piscine des Ormes viewport!
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(BG_DARK).inner_margin(egui::Margin::same(6)))
            .show(ctx, |ui| {
                if let Some(tex) = &self.tex {
                    let avail = ui.available_size();
                    let aspect = (self.last_render.width as f32) / (self.last_render.height as f32).max(1.0);
                    let mut draw_w = avail.x;
                    let mut draw_h = draw_w / aspect;
                    if draw_h > avail.y {
                        draw_h = avail.y;
                        draw_w = draw_h * aspect;
                    }
                    ui.centered_and_justified(|ui| {
                        ui.image((tex.id(), Vec2::new(draw_w, draw_h)));
                    });
                }
            });
    }
}

impl eframe::App for AfterlightApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.draw_ui(ctx);
    }
}
