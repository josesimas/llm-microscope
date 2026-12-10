//! Menu bar, status bar, tensor list and inspector.

use super::App;
use super::canvas::{ViewSettings, format_value};
use egui::{Color32, RichText, Sense, Stroke, pos2, vec2};
use llm_microscope::layout::Arrangement;
use llm_microscope::mapping::{Centre, Colormap, Curve, Display, Highlight, Mapping, RangeMode, Scope};
use llm_microscope::pyramid::disk::cache_size;
use llm_microscope::pyramid::{Aggregate, BuildState, TensorStats, ViewMode};
use std::path::PathBuf;

pub fn human_bytes(n: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut v = n as f64;
    let mut u = 0;
    while v >= 1024.0 && u < UNITS.len() - 1 {
        v /= 1024.0;
        u += 1;
    }
    if u == 0 { format!("{n} B") } else { format!("{v:.1} {}", UNITS[u]) }
}

pub fn human_count(n: u64) -> String {
    let v = n as f64;
    if v >= 1e9 {
        format!("{:.2} B", v / 1e9)
    } else if v >= 1e6 {
        format!("{:.1} M", v / 1e6)
    } else if v >= 1e3 {
        format!("{:.1} K", v / 1e3)
    } else {
        n.to_string()
    }
}

impl App {
    pub(super) fn menu(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        egui::MenuBar::new().ui(ui, |ui| {
            ui.menu_button("File", |ui| {
                if ui.button("Open…").clicked() {
                    ui.close();
                    self.open_dialog(&ctx);
                }
                if ui.button("Open sample model").clicked() {
                    ui.close();
                    self.open_sample(&ctx);
                }
                if ui
                    .button("Open sample comparison")
                    .on_hover_text("The sample model compared with a copy in which a few tensors were changed.")
                    .clicked()
                {
                    ui.close();
                    self.open_sample_comparison(&ctx);
                }
                ui.menu_button("Recent", |ui| {
                    if self.settings.recent.is_empty() {
                        ui.weak("No recent files");
                    }
                    let mut pick = None;
                    for r in &self.settings.recent {
                        let name =
                            PathBuf::from(r).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                        if ui.button(name).on_hover_text(r).clicked() {
                            pick = Some(PathBuf::from(r));
                        }
                    }
                    if let Some(p) = pick {
                        ui.close();
                        self.open(&p, &ctx);
                    }
                });
                ui.separator();
                if ui
                    .add_enabled(self.doc.is_some(), egui::Button::new("Compare with…"))
                    .on_hover_text(
                        "Open a second model and show the difference: each weight of this model minus the same \
                         weight of the other. Tensors are matched by name and must have the same shape.",
                    )
                    .clicked()
                {
                    ui.close();
                    self.compare_dialog(&ctx);
                }
                let comparing = self.doc.as_ref().is_some_and(|d| d.store.reference().is_some());
                if ui.add_enabled(comparing, egui::Button::new("Stop comparing")).clicked() {
                    ui.close();
                    self.compare(None, &ctx);
                }
                ui.separator();
                if ui.add_enabled(self.doc.is_some(), egui::Button::new("Export view as PNG…")).clicked() {
                    ui.close();
                    self.export_requested = true;
                }
                let flat = self.doc.is_some() && !self.settings.view.three_d();
                let large = ui
                    .add_enabled(flat, egui::Button::new("Export large PNG for printing…"))
                    .on_hover_text("Draws the flat view at a resolution of your choice, far beyond that of the window.")
                    .on_disabled_hover_text("Large pictures are drawn of the flat view: switch View to Flat.");
                if large.clicked() {
                    ui.close();
                    self.export_dialog.get_or_insert_default();
                }
                let turn = ui
                    .add_enabled(
                        self.doc.is_some() && self.settings.view.three_d() && self.video.is_none(),
                        egui::Button::new("Export a turn as video…"),
                    )
                    .on_hover_text(
                        "Turns the 3D view once around from where it is now and saves that as an MP4 file that \
                         can be looped. The video shows the 3D view as it is, at the size it has in the window. \
                         Esc cancels. Needs ffmpeg.",
                    )
                    .on_disabled_hover_text(
                        "A turn is recorded of the 3D view: choose an arrangement in 3D or 3D columns.",
                    );
                if turn.clicked() {
                    ui.close();
                    self.turn_requested = true;
                }
                ui.horizontal(|ui| {
                    ui.label("Turn takes");
                    ui.add(egui::DragValue::new(&mut self.turn_seconds).range(1.0..=120.0).speed(0.5).suffix(" s"))
                        .on_hover_text("How long the video of a turn is: longer turns more slowly.");
                    ui.checkbox(&mut self.turn_gif, "GIF too").on_hover_text(
                        "Also saves the turn as a GIF for a web page, beside the video and under the same name: \
                         640 pixels wide, 15 frames a second, playing over and over.",
                    );
                });
                ui.separator();
                if ui.button("Quit").clicked() {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
            });
            ui.menu_button("View", |ui| {
                if ui.button("Fit whole model    F").clicked() {
                    self.selected = None;
                    self.canvas.fit_all = true;
                    ui.close();
                }
                if ui.button("One weight per pixel    1").clicked() {
                    if let Some(doc) = &self.doc {
                        let f = 1.0 / self.canvas.camera.zoom;
                        self.canvas.zoom_by(doc, f);
                    }
                    ui.close();
                }
                ui.separator();
                ui.checkbox(&mut self.settings.view.labels, "Tensor names");
                ui.checkbox(&mut self.settings.view.outlines, "Tensor outlines");
                ui.checkbox(&mut self.settings.view.values, "Weight values at high zoom");
                ui.checkbox(&mut self.settings.view.minimap, "Minimap");
                ui.separator();
                ui.checkbox(&mut self.analysis.open, "Analysis window").on_hover_text(
                    "Charts worked out on request: the logit lens, figures across the blocks, one neuron over the \
                     text, the strength of rows and columns, singular values and a map of the token embedding.",
                );
                ui.separator();
                ui.checkbox(&mut self.settings.view.columns, "3D columns");
                ui.checkbox(&mut self.settings.view.lines, "3D: lines instead of columns");
                ui.menu_button("Arrangement", |ui| {
                    for a in Arrangement::ALL {
                        ui.radio_value(&mut self.settings.view.arrangement, a, a.label());
                    }
                });
                ui.menu_button("Background", |ui| {
                    for b in super::canvas::Background::ALL {
                        ui.radio_value(&mut self.settings.view.background, b, b.label());
                    }
                });
                let mut run = !self.settings.hide_run_panel;
                if ui.checkbox(&mut run, "Run panel").changed() {
                    self.settings.hide_run_panel = !run;
                }
            });
            ui.menu_button("Cache", |ui| {
                let mut background = self.settings.background_build.unwrap_or(true);
                if ui
                    .checkbox(&mut background, "Build zoom levels for the whole model in the background")
                    .on_hover_text("When off, only tensors that are on screen are processed.")
                    .changed()
                {
                    self.settings.background_build = Some(background);
                    if let Some(doc) = &self.doc {
                        doc.store.set_background(background);
                    }
                }
                ui.separator();
                let size = *self.cache_size.get_or_insert_with(|| cache_size(&self.cache_root));
                ui.label(format!("Cache on disk: {}", human_bytes(size)));
                ui.weak(self.cache_root.display().to_string());
                if ui.button("Refresh size").clicked() {
                    self.cache_size = None;
                }
                if ui.button("Clear cache").clicked() {
                    ui.close();
                    self.clear_cache(&ctx);
                }
            });
        });
    }

    pub(super) fn status(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if let Some(e) = &self.error {
                ui.colored_label(Color32::from_rgb(255, 120, 110), e);
                return;
            }
            let Some(doc) = &self.doc else {
                ui.weak("No model open");
                return;
            };
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let z = self.canvas.camera.zoom;
                let zoom = if z >= 1.0 { format!("{z:.1} px per weight") } else { format!("{:.0} weights per px", 1.0 / (z * z)) };
                ui.monospace(zoom);
                ui.separator();
                let p = doc.store.progress();
                if p.built < p.total {
                    let text = if doc.store.background() || p.built > 0 {
                        format!("Zoom levels: {} / {} tensors", p.built, p.total)
                    } else {
                        "Zoom levels: on demand".to_string()
                    };
                    ui.add(egui::ProgressBar::new(p.built as f32 / p.total.max(1) as f32).desired_width(90.0));
                    ui.label(text);
                    ui.separator();
                }
                if self.canvas.info.preview_tiles > 0 {
                    ui.label(RichText::new("Sampled preview").color(Color32::from_rgb(255, 196, 86))).on_hover_text(
                        "Some of what is shown is drawn from a sample of the weights. It is replaced once every weight has been read.",
                    );
                    ui.separator();
                }
                if let Some(msg) = &self.notice {
                    ui.colored_label(Color32::from_rgb(255, 120, 110), msg);
                    ui.separator();
                }
                if let Some(msg) = self.export_result.lock().unwrap().clone() {
                    ui.weak(msg);
                    ui.separator();
                }
                if let Some(job) = &self.export_job {
                    if ui.small_button("Cancel").clicked() {
                        job.cancel();
                    }
                    ui.label(format!("Exporting the picture: {:.0} %", job.progress() * 100.0));
                    ui.separator();
                }
                if let Some(v) = &mut self.video {
                    if v.encoding() {
                        ui.spinner();
                        ui.label(if v.turn.is_some() && self.turn_gif {
                            "Writing the video and the GIF…"
                        } else {
                            "Writing the video…"
                        });
                    } else {
                        if ui.small_button("Cancel").on_hover_text("Or press Esc").clicked() {
                            v.cancel();
                        }
                        let what = if v.turn.is_some() { "frame" } else { "token" };
                        ui.label(format!("Recording video: {what} {} of {}", (v.token + 1).min(v.total), v.total));
                    }
                    ui.separator();
                }
                ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| match &self.canvas.hover {
                    Some(h) => {
                        let mut text = match doc.model.tensors.get(h.tensor as usize) {
                            Some(meta) => format!("{}   row {}  col {}", meta.name, h.row, h.col),
                            None => match h.index {
                                Some(rank) => format!("All weights, sorted by value   rank {}", rank + 1),
                                None => "All weights, sorted by value".to_string(),
                            },
                        };
                        match (h.index, h.value) {
                            (None, _) => text += "   (padding)",
                            (_, Some(v)) => text += &format!("   value {}", format_value_exact(v)),
                            _ => {}
                        }
                        if let (Some(v), Some(x)) = (h.value, h.input) {
                            text += &format!("   × input {}   = {}", format_value_exact(x), format_value_exact(v * x));
                        }
                        if let (Some(v), Some(o)) = (h.value, h.other) {
                            text += &format!("   other {}   difference {}", format_value_exact(o), format_value_exact(v - o));
                        }
                        if let Some(c) = h.code {
                            text += &format!("   code {c}");
                        }
                        ui.add(egui::Label::new(RichText::new(text).monospace()).truncate());
                    }
                    None => {
                        ui.weak("Scroll to zoom, drag to pan, click a tensor to inspect it, double-click to fit it");
                    }
                });
            });
        });
    }

    pub(super) fn welcome(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        ui.painter().rect_filled(ui.max_rect(), 0.0, Color32::from_rgb(14, 15, 17));
        ui.vertical_centered(|ui| {
            ui.add_space(ui.available_height() * 0.3);
            ui.heading("LLM Microscope");
            ui.add_space(6.0);
            ui.label("Open a safetensors or GGUF file, or drop one on this window.");
            ui.add_space(14.0);
            if ui.button("  Open a model…  ").clicked() {
                self.open_dialog(&ctx);
            }
            ui.add_space(4.0);
            if ui.button("  Open the sample model  ").clicked() {
                self.open_sample(&ctx);
            }
            if let Some(e) = &self.error {
                ui.add_space(14.0);
                ui.colored_label(Color32::from_rgb(255, 120, 110), e);
            }
        });
    }

    pub(super) fn tensor_list(&mut self, ui: &mut egui::Ui) {
        let Some(doc) = &self.doc else { return };
        ui.add_space(4.0);
        ui.add(
            egui::TextEdit::singleline(&mut self.search)
                .hint_text("Filter tensors by name")
                .desired_width(f32::INFINITY),
        );
        ui.add_space(2.0);
        let needle = self.search.to_lowercase();
        let mut clicked = None;
        let row = |ui: &mut egui::Ui, t: u32, label: &str, selected: Option<u32>| -> bool {
            let meta = &doc.model.tensors[t as usize];
            let text = format!("{label}   {}  {}", meta.shape_string(), meta.dtype.name());
            let r = ui.add(egui::Button::selectable(selected == Some(t), text).truncate());
            r.on_hover_text(format!(
                "{}\n{} · {} · {}",
                meta.name,
                meta.shape_string(),
                meta.dtype.name(),
                human_bytes(meta.byte_len)
            ))
            .clicked()
        };
        if !needle.is_empty() {
            let matches: Vec<u32> = (0..doc.model.tensors.len() as u32)
                .filter(|&i| doc.model.tensors[i as usize].name.to_lowercase().contains(&needle))
                .collect();
            ui.weak(format!("{} of {} tensors", matches.len(), doc.model.tensors.len()));
            let h = ui.text_style_height(&egui::TextStyle::Button) + 2.0;
            egui::ScrollArea::vertical().auto_shrink(false).show_rows(ui, h, matches.len(), |ui, range| {
                for &t in &matches[range] {
                    if row(ui, t, &doc.model.tensors[t as usize].name, self.selected) {
                        clicked = Some(t);
                    }
                }
            });
        } else {
            egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
                for group in &doc.logical.groups {
                    let weights: u64 = group.tensors.iter().map(|&t| doc.model.tensors[t as usize].count).sum();
                    let title = format!("{}   ({}, {})", group.label, group.tensors.len(), human_count(weights));
                    egui::CollapsingHeader::new(title)
                        .id_salt(&group.label)
                        .default_open(doc.logical.groups.len() <= 3)
                        .show(ui, |ui| {
                            for &t in &group.tensors {
                                let name = &doc.model.tensors[t as usize].name;
                                // Inside a block, the block prefix is noise.
                                let short = name
                                    .strip_prefix(group.label.as_str())
                                    .map(|s| s.trim_start_matches('.'))
                                    .unwrap_or(name);
                                if row(ui, t, short, self.selected) {
                                    clicked = Some(t);
                                }
                            }
                        });
                }
            });
        }
        if let Some(t) = clicked {
            self.selected = Some(t);
            self.canvas.fit_tensor = Some(t);
        }
    }

    pub(super) fn inspector(&mut self, ui: &mut egui::Ui) {
        let Some(doc) = &self.doc else { return };
        egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
            ui.add_space(4.0);
            ui.strong("Display");
            let running = doc.store.activations().is_some();
            let comparing = doc.store.reference().is_some();
            display_controls(ui, &mut self.settings.mapping, &mut self.settings.view, comparing, running);
            ui.separator();

            let shown = self.selected.or(self.canvas.hover.as_ref().map(|h| h.tensor));
            // The rectangle of all weights in order of value is no tensor.
            let shown = shown.filter(|&t| (t as usize) < doc.model.tensors.len());
            ui.strong(if self.selected.is_some() { "Selected tensor" } else { "Tensor under pointer" });
            match shown {
                None => {
                    ui.weak("Point at a tensor, or click one to keep it here.");
                }
                Some(t) => {
                    let meta = &doc.model.tensors[t as usize];
                    ui.add(egui::Label::new(RichText::new(&meta.name).monospace()).wrap());
                    let pair = doc.store.reference().map(|r| (r, r.pairs[t as usize]));
                    let contrib = doc
                        .store
                        .activations()
                        .filter(|a| a.scales.get(t as usize).is_some_and(Option::is_some))
                        .map(|a| a.epoch);
                    let mode = match (self.settings.mapping.display, &pair) {
                        (Display::Contribution, _) if contrib.is_some() => ViewMode::Contrib(contrib.unwrap()),
                        (Display::Codes, _) if meta.dtype.is_quantized() => ViewMode::Codes,
                        (Display::Steps, _) if meta.dtype.is_quantized() => ViewMode::Steps,
                        (Display::Diff, Some((_, Ok(_)))) => ViewMode::Diff,
                        _ => ViewMode::Scalar,
                    };
                    let stats = doc.store.stats(doc.view(t, mode));
                    egui::Grid::new("tensor-grid").num_columns(2).spacing([12.0, 3.0]).show(ui, |ui| {
                        let mut kv = |k: &str, v: String| {
                            ui.weak(k);
                            ui.monospace(v);
                            ui.end_row();
                        };
                        kv("Shape", meta.shape_string());
                        match pair.as_ref().and_then(|(r, _)| r.meta(t)).map(|o| o.dtype.name()) {
                            Some(other) if other != meta.dtype.name() => {
                                kv("Type", format!("{} − {}", meta.dtype.name(), other))
                            }
                            _ => kv("Type", meta.dtype.name()),
                        }
                        kv("Weights", format!("{} ({})", meta.count, human_count(meta.count)));
                        kv("Size", human_bytes(meta.byte_len));
                        if meta.rows * meta.cols != meta.count || meta.shape.len() != 2 {
                            kv("Drawn as", format!("{} × {}", meta.rows, meta.cols));
                        }
                        if let Some(s) = &stats {
                            let approx = if s.exact { "" } else { " ≈" };
                            if mode == ViewMode::Diff {
                                // Size of the difference next to the size of the weights themselves.
                                let rms = |s: &TensorStats| (s.mean * s.mean + s.std * s.std).sqrt();
                                kv("Diff. RMS", format!("{}{approx}", format_value(rms(s))));
                                if let Some(base) =
                                    doc.store.stats(doc.view(t, ViewMode::Scalar)).filter(|b| rms(b) > 0.0)
                                {
                                    kv("Relative", format!("{:.3} %{approx}", 100.0 * rms(s) / rms(&base)));
                                }
                            }
                            kv("Mean", format!("{}{approx}", format_value(s.mean)));
                            kv("Std dev", format!("{}{approx}", format_value(s.std)));
                            kv("Min", format!("{}{approx}", format_value(s.min)));
                            kv("Max", format!("{}{approx}", format_value(s.max)));
                            if s.has_nan || s.has_inf {
                                let what = match (s.has_nan, s.has_inf) {
                                    (true, true) => "NaN and Inf",
                                    (true, false) => "NaN",
                                    _ => "Inf",
                                };
                                kv("Non-finite", what.to_string());
                            }
                        }
                    });
                    if matches!(mode, ViewMode::Contrib(_)) {
                        ui.weak("Figures are of weight × input for the selected token.");
                    } else if self.settings.mapping.display == Display::Contribution && meta.drawable() {
                        ui.weak("This tensor was not multiplied by anything in this run.");
                    }
                    if mode == ViewMode::Diff {
                        let same = stats.as_ref().is_some_and(|s| s.min == 0.0 && s.max == 0.0 && !s.has_nan);
                        ui.weak(match (same, stats.as_ref().is_some_and(|s| s.exact)) {
                            (true, true) => "Identical in both models.",
                            (true, false) => "No difference in the sampled weights.",
                            _ => "Figures are of the difference: this model minus the other.",
                        });
                    } else if let Some((_, Err(why))) = &pair {
                        ui.weak(format!("Not compared: {why}."));
                    }
                    if !meta.drawable() {
                        ui.weak("This tensor's type cannot be decoded, so it is not drawn.");
                    } else if let Some(s) = &stats {
                        if !s.exact && !matches!(mode, ViewMode::Contrib(_)) {
                            let state = doc.store.build_state(doc.view(t, mode));
                            let note = match state {
                                BuildState::Failed => "≈ from a sample; reading the full tensor failed.",
                                _ => "≈ from a sample; exact once the tensor has been read in full.",
                            };
                            ui.weak(note);
                        }
                        ui.add_space(4.0);
                        let what = match mode {
                            ViewMode::Codes => "Codes",
                            ViewMode::Steps => "Quantization steps",
                            ViewMode::Diff => "Differences",
                            ViewMode::Contrib(_) => "Contributions",
                            _ => "Values",
                        };
                        let pick = self.selected.filter(|&sel| sel == t);
                        histogram(ui, s, &self.settings.mapping, what, pick, &mut self.highlight);
                    } else {
                        ui.weak("Reading statistics…");
                    }
                    if self.selected.is_some() && ui.button("Clear selection").clicked() {
                        self.selected = None;
                    }
                }
            }
            ui.separator();

            ui.strong("Model");
            egui::Grid::new("model-grid").num_columns(2).spacing([12.0, 3.0]).show(ui, |ui| {
                let mut kv = |k: &str, v: String| {
                    ui.weak(k);
                    ui.add(egui::Label::new(RichText::new(v).monospace()).wrap());
                    ui.end_row();
                };
                kv("File", doc.model.display_name());
                if doc.model.files.len() > 1 {
                    kv("Parts", doc.model.files.len().to_string());
                }
                kv("Format", doc.model.format.to_string());
                kv("Size", human_bytes(doc.model.total_bytes()));
                kv("Tensors", doc.model.tensors.len().to_string());
                kv("Weights", format!("{} ({})", doc.model.total_weights(), human_count(doc.model.total_weights())));
                if let Some(r) = doc.store.reference() {
                    kv("Compared with", r.model.display_name());
                    kv("Matched", format!("{} of {} tensors", r.paired(), doc.model.tensors.len()));
                }
            });
            egui::CollapsingHeader::new("Weights by type").default_open(true).show(ui, |ui| {
                let mut by_type: Vec<(String, u64)> = Vec::new();
                for t in &doc.model.tensors {
                    let name = t.dtype.name();
                    match by_type.iter_mut().find(|(n, _)| *n == name) {
                        Some(e) => e.1 += t.count,
                        None => by_type.push((name, t.count)),
                    }
                }
                by_type.sort_by_key(|e| std::cmp::Reverse(e.1));
                let total = doc.model.total_weights().max(1) as f64;
                for (name, count) in by_type {
                    ui.monospace(format!("{name:<8} {:>5.1} %   {}", count as f64 / total * 100.0, human_count(count)));
                }
            });
            if !doc.model.metadata.is_empty() {
                egui::CollapsingHeader::new(format!("Metadata ({})", doc.model.metadata.len())).show(ui, |ui| {
                    for (k, v) in &doc.model.metadata {
                        ui.add(egui::Label::new(RichText::new(k).weak().small()).wrap());
                        ui.add(egui::Label::new(RichText::new(v).monospace().small()).wrap());
                        ui.add_space(3.0);
                    }
                });
            }
        });
    }
}

/// Every digit of an `f32`, for the readout of a single weight.
fn format_value_exact(v: f32) -> String {
    if v != 0.0 && v.is_finite() && !(1e-4..1e6).contains(&v.abs()) { format!("{v:e}") } else { format!("{v}") }
}

/// The controls of the Display panel in one grid, in four groups set apart by space: what is
/// shown, its colours, the scale of the colours, and where and how the weights are drawn.
fn display_controls(ui: &mut egui::Ui, m: &mut Mapping, view: &mut ViewSettings, comparing: bool, running: bool) {
    // An empty row between two groups.
    let gap = |ui: &mut egui::Ui| {
        ui.allocate_space(vec2(0.0, 3.0));
        ui.end_row();
    };
    egui::Grid::new("mapping-grid").num_columns(2).spacing([12.0, 5.0]).show(ui, |ui| {
        ui.label("Show");
        egui::ComboBox::from_id_salt("display")
            .selected_text(match m.display {
                Display::Values => "Weight values",
                Display::Codes => "Quantization codes",
                Display::Steps => "Quantization steps",
                Display::Diff => "Difference",
                Display::Contribution => "Contributions",
            })
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut m.display, Display::Values, "Weight values");
                ui.selectable_value(&mut m.display, Display::Codes, "Quantization codes").on_hover_text(
                    "The raw integers stored in quantized tensors, before scaling. Other tensors show their values.",
                );
                ui.selectable_value(&mut m.display, Display::Steps, "Quantization steps").on_hover_text(
                    "For quantized tensors: how far apart the values of two neighbouring codes are around each \
                     weight, which is the scale the quantizer chose for that group of weights. Bright groups had to \
                     stretch to fit a large weight, and are stored more coarsely. Other tensors show their values.",
                );
                if running {
                    ui.selectable_value(&mut m.display, Display::Contribution, "Contributions").on_hover_text(
                        "Each weight times the activation that met it for the token selected in the run panel.",
                    );
                }
                if comparing {
                    ui.selectable_value(&mut m.display, Display::Diff, "Difference")
                        .on_hover_text("Each weight of this model minus the same weight of the model compared with.");
                }
            });
        ui.end_row();

        ui.label("Zoomed out").on_hover_text("How the weights under one pixel are combined when there are several.");
        egui::ComboBox::from_id_salt("aggregate").selected_text(m.aggregate.label()).show_ui(ui, |ui| {
            for a in Aggregate::ALL {
                ui.selectable_value(&mut m.aggregate, a, a.label());
            }
        });
        ui.end_row();
        gap(ui);

        ui.label("Colours");
        egui::ComboBox::from_id_salt("colormap").selected_text(m.colormap.label()).show_ui(ui, |ui| {
            for c in Colormap::ALL {
                let item = ui.selectable_value(&mut m.colormap, c, c.label());
                if c == Colormap::Rgb {
                    item.on_hover_text(
                        "Three consecutive weights in a row become the red, green and blue of one pixel, so every tensor is drawn a third as wide. Quantization codes stay grey.",
                    );
                }
            }
        });
        ui.end_row();

        ui.label("Darkest").on_hover_text("How bright the darkest point of the picture is.");
        ui.add(egui::Slider::new(&mut m.darkest, 0.0..=0.9)).on_hover_text(
            "The brightness of the darkest point of the picture: 0 is black. Brightness then works on the range from here up to white.",
        );
        ui.end_row();

        ui.label("Brightness");
        ui.add(egui::Slider::new(&mut m.brightness, 0.4..=5.0).logarithmic(true))
            .on_hover_text("Lightens or darkens the whole picture, in the flat and the 3D view.");
        ui.end_row();
        gap(ui);

        ui.label("Scale");
        ui.horizontal(|ui| {
            ui.selectable_value(&mut m.range, RangeMode::Sigma, "± σ")
                .on_hover_text("A multiple of the standard deviation.");
            ui.selectable_value(&mut m.range, RangeMode::MinMax, "Min – max").on_hover_text("The tensor's full range.");
        });
        ui.end_row();

        ui.label("Width");
        ui.add_enabled(
            m.range == RangeMode::Sigma,
            egui::Slider::new(&mut m.sigmas, 0.25..=12.0).logarithmic(true).suffix(" σ"),
        );
        ui.end_row();

        ui.label("Centre").on_hover_text("The value drawn in the middle colour.");
        ui.horizontal(|ui| {
            ui.selectable_value(&mut m.centre, Centre::Auto, "Auto")
                .on_hover_text("Zero, unless the tensor's values sit far from zero, such as norm gains near 1.");
            ui.selectable_value(&mut m.centre, Centre::Zero, "Zero");
            ui.selectable_value(&mut m.centre, Centre::Mean, "Mean");
        });
        ui.end_row();

        ui.label("Curve");
        ui.horizontal(|ui| {
            ui.selectable_value(&mut m.curve, Curve::Linear, "Linear");
            ui.selectable_value(&mut m.curve, Curve::Asinh, "Asinh")
                .on_hover_text("Stretches small values and compresses large ones. Useful with the min – max scale.");
        });
        ui.end_row();

        ui.label("Scale per");
        ui.horizontal(|ui| {
            ui.selectable_value(&mut m.scope, Scope::Tensor, "Tensor")
                .on_hover_text("Each tensor uses its own statistics, so every tensor has contrast.");
            ui.selectable_value(&mut m.scope, Scope::Model, "Model")
                .on_hover_text("One scale for all tensors, so brightness can be compared between them.");
        });
        ui.end_row();
        gap(ui);

        ui.label("Arrangement");
        egui::ComboBox::from_id_salt("arrangement").selected_text(view.arrangement.label()).show_ui(ui, |ui| {
            let hints = [
                "Every tensor in its own shape, grouped by block.",
                "One rectangle of all weights in the order they have in the file. Every tensor is as wide as the                  rectangle and starts on a new row.",
                "One rectangle of all weights in order of value, smallest first. The weights are no longer told                  apart by tensor.",
                "One square of all weights in the order they have in the file, wound into a square spiral: the first weight is in the middle and the others go round it, ring after ring.",
                "One disc of all weights in the order they have in the file, wound into a round spiral: the first weight is in the middle and the others go round it in rings one weight thick.",
                "The square spiral from the end of the file backwards: the last weight is in the middle and the first one outermost.",
                "The round spiral from the end of the file backwards: the last weight is in the middle and the first one at the rim.",
                "Every tensor in its own shape, one floating above the other as a network is usually drawn: the embedding at the bottom, the blocks above it in order and the output on top. Drawn in 3D.",
                "The square spiral as a stepped pyramid: the first weight of the file is the top, and the spiral runs down the sides as it winds outwards. Drawn in 3D.",
                "The round spiral as a cone: the first weight of the file is the tip, and the spiral runs down around it like a helix as it winds outwards. Drawn in 3D.",
                "All tensors in the order of the file on one ribbon, coiled around a cylinder like a spring: the first weight of the file is at the top, and the ribbon winds downwards with space between its turns. Drawn in 3D.",
                "All tensors in the order of the file, wrapped around a sphere: the first weight of the file is at the top pole and the last at the bottom one, and every weight has the same share of the surface. Drawn in 3D.",
                "The groups of the logical arrangement, each as one disc: all the weights of a block in the order of the file, wound into a round spiral.",
                "The plant seen from above, drawn flat: the largest block is a round spiral in the middle, and every other block is a stem that starts thin at its middle, runs out to its own side and spreads at its end, bending around the middle as the water of a turning sprinkler does.",
                "The round spirals of the blocks as a plant: the largest block is the base, a slice off the top of a sphere, and every other block is a tight helix around a thin stem that grows from the top of the base, bends over to its own side and widens towards its end. Drawn in 3D.",
            ];
            for (a, hint) in Arrangement::ALL.into_iter().zip(hints) {
                ui.selectable_value(&mut view.arrangement, a, a.label()).on_hover_text(hint);
            }
        });
        ui.end_row();

        ui.label("View");
        let stacked = view.arrangement == Arrangement::Stacked;
        let only_3d = view.arrangement.only_3d();
        ui.horizontal(|ui| {
            // Tensors that are stacked, the helixes, the sphere and the plant can only be drawn in 3D.
            let mut columns = view.columns || only_3d;
            ui.add_enabled_ui(!only_3d, |ui| ui.selectable_value(&mut columns, false, "Flat"));
            if !only_3d {
                view.columns = columns;
            }
            ui.selectable_value(&mut view.columns, true, "3D columns").on_hover_text(
                "Each weight is a column as high as its value; zoomed out, as high as what \"Zoomed out\" makes of                  the weights under it. Drag to turn, right-drag or Shift-drag to move, scroll to zoom.",
            );
        });
        ui.end_row();

        // A sphere has nothing to space out.
        if only_3d && view.arrangement != Arrangement::Sphere {
            ui.label("Spacing");
            ui.add(egui::Slider::new(&mut view.spacing, 0.25..=16.0).logarithmic(true)).on_hover_text(if stacked {
                "The space between one tensor of the stack and the next."
            } else if view.arrangement == Arrangement::Coil {
                "The space between one turn of the helix and the next."
            } else if view.arrangement == Arrangement::Plant {
                "How long the stems are: the space between one turn of their helixes and the next."
            } else {
                "The space between one turn of the spiral and the next: how steeply it climbs."
            });
            ui.end_row();
        }
        if view.three_d() {
            ui.label("Height");
            ui.add(egui::Slider::new(&mut view.column_height, 0.05..=4.0).logarithmic(true));
            ui.end_row();

            ui.label("Drawn as");
            ui.horizontal(|ui| {
                ui.selectable_value(&mut view.lines, false, "Columns");
                ui.selectable_value(&mut view.lines, true, "Lines").on_hover_text(
                    "A thin vertical line for every weight instead of a solid column: one to two pixels wide,                      side by side without gaps.",
                );
            });
            ui.end_row();

            ui.label("Light");
            ui.horizontal(|ui| {
                ui.selectable_value(&mut view.light_follows, false, "In the scene")
                    .on_hover_text("The light stays where it is while the view is turned.");
                ui.selectable_value(&mut view.light_follows, true, "With the camera").on_hover_text(
                    "The light turns with the view, so what faces the camera is always lit the same way.",
                );
            });
            ui.end_row();

            ui.label("Light from");
            ui.add(egui::Slider::new(&mut view.light_turn, 0.0..=360.0).suffix("°")).on_hover_text(
                "The side the light comes from, as an angle around the scene; with the camera, 0° is from behind it \
                 and 90° from its right.",
            );
            ui.end_row();

            ui.label("Light height");
            ui.add(egui::Slider::new(&mut view.light_rise, 0.0..=90.0).suffix("°"))
                .on_hover_text("How high the light stands: 0° is level, 90° straight above.");
            ui.end_row();

            ui.label("Shading");
            ui.add(egui::Slider::new(&mut view.shading, 0.0..=3.0)).on_hover_text(
                "How strongly the light shades the columns and the shapes they stand on. At 0 every weight has \
                 exactly the colour of the flat view.",
            );
            ui.end_row();
        }
    });
    ui.add_space(4.0);
    if ui
        .small_button("Reset")
        .on_hover_text("Puts what is shown, the colours and the scale back as they were.")
        .clicked()
    {
        *m = Mapping::default();
    }
}

/// Histogram of a sample of the weights, with the colour scale of the 1:1 view marked.
/// The distribution chart. Scroll zooms, drag moves, double-click shows everything again.
/// With `tensor` given, clicking a bar picks out the weights of its values in `highlight`.
fn histogram(
    ui: &mut egui::Ui,
    stats: &TensorStats,
    mapping: &Mapping,
    what: &str,
    tensor: Option<u32>,
    highlight: &mut Option<Highlight>,
) {
    let hist = &stats.hist;
    let n = hist.bins.len().max(1);
    let width = ui.available_width();
    let (rect, response) = ui.allocate_exact_size(vec2(width, 96.0), Sense::click_and_drag());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 3.0, Color32::from_rgb(22, 24, 28));
    let plot = rect.shrink2(vec2(4.0, 6.0));

    // The part of the chart shown, as fractions of its whole width.
    let id = ui.scope_id().with("distribution-view");
    let (mut from, mut to): (f32, f32) = ui.data(|d| d.get_temp(id)).unwrap_or((0.0, 1.0));
    let at = |x: f32, from: f32, to: f32| from + (x - plot.left()) / plot.width() * (to - from);
    if let Some(p) = response.hover_pos() {
        let (scroll, pinch) = ui.input(|i| (i.smooth_scroll_delta().y, i.zoom_delta()));
        let factor = (-scroll * 0.006).exp() / pinch;
        if factor != 1.0 {
            let anchor = at(p.x, from, to);
            // Never closer than four bars across.
            let span = ((to - from) * factor).clamp((4.0 / n as f32).min(1.0), 1.0);
            let share = (anchor - from) / (to - from);
            from = (anchor - share * span).clamp(0.0, 1.0 - span);
            to = from + span;
            // The panel around the chart must not scroll as well.
            ui.input_mut(|i| i.smooth_scroll_delta = egui::Vec2::ZERO);
        }
    }
    if response.dragged() {
        let span = to - from;
        from = (from - response.drag_delta().x / plot.width() * span).clamp(0.0, 1.0 - span);
        to = from + span;
    }
    if response.double_clicked() {
        (from, to) = (0.0, 1.0);
    }
    ui.data_mut(|d| d.insert_temp(id, (from, to)));
    let span = to - from;

    let bin_w = (hist.hi - hist.lo) / n as f32;
    let value_x = |v: f32| plot.left() + ((v - hist.lo) / (hist.hi - hist.lo) - from) / span * plot.width();
    let first = ((from * n as f32) as usize).min(n - 1);
    let last = ((to * n as f32).ceil() as usize).clamp(first + 1, n);
    let hovered = response
        .hover_pos()
        .filter(|p| plot.x_range().contains(p.x))
        .map(|p| ((at(p.x, from, to) * n as f32) as usize).min(n - 1));
    // Heights are relative to the tallest bar in view, so zooming in on a tail raises it.
    let peak = hist.bins[first..last].iter().copied().max().unwrap_or(0).max(1) as f32;
    let bar_w = (plot.width() / (span * n as f32)).max(1.0);
    for i in first..last {
        let count = hist.bins[i];
        if count == 0 {
            continue;
        }
        // Square-root height keeps the tails visible.
        let h = (count as f32 / peak).sqrt() * plot.height();
        let x = value_x(hist.lo + i as f32 * bin_w);
        let colour =
            if hovered == Some(i) { Color32::from_rgb(190, 210, 235) } else { Color32::from_rgb(120, 150, 190) };
        painter.rect_filled(
            egui::Rect::from_min_max(pos2(x, plot.bottom() - h), pos2(x + bar_w, plot.bottom())),
            0.0,
            colour,
        );
    }
    let [r, g, b, _] = llm_microscope::mapping::HIGHLIGHT_COLOUR;
    let yellow = Color32::from_rgb(r, g, b);
    if let Some(h) = highlight.filter(|h| Some(h.tensor) == tensor) {
        let (x0, x1) = (value_x(h.lo), value_x(h.hi).max(value_x(h.lo) + 1.5));
        painter.rect_filled(
            egui::Rect::from_min_max(pos2(x0, plot.top()), pos2(x1, plot.bottom())),
            0.0,
            yellow.gamma_multiply(0.75),
        );
    }
    let norm = mapping.norm(stats, 0, false);
    for v in [norm.lo(), norm.hi()] {
        let x = value_x(v);
        if x >= rect.left() && x <= rect.right() {
            painter.line_segment(
                [pos2(x, rect.top()), pos2(x, rect.bottom())],
                Stroke::new(1.0, Color32::from_rgb(255, 176, 46)),
            );
        }
    }

    let range = |i: usize| (hist.lo + i as f32 * bin_w, hist.lo + (i + 1) as f32 * bin_w);
    if let Some(i) = hovered {
        let total: u64 = hist.bins.iter().map(|&c| c as u64).sum::<u64>() + hist.below as u64 + hist.above as u64;
        let (lo, hi) = range(i);
        response.clone().on_hover_text_at_pointer(format!(
            "{} … {}\n{} of {} sampled weights ({:.2} %)",
            format_value(lo),
            format_value(hi),
            hist.bins[i],
            total,
            hist.bins[i] as f64 * 100.0 / total.max(1) as f64
        ));
        if let (Some(tensor), true, false) = (tensor, response.clicked(), response.double_clicked()) {
            let (lo, hi) = range(i);
            // The last bar also holds the largest value itself.
            let hi = if i + 1 == n { hist.hi.next_up() } else { hi };
            let picked = Highlight { tensor, lo, hi };
            *highlight = if *highlight == Some(picked) { None } else { Some(picked) };
        }
    }

    ui.horizontal(|ui| {
        ui.small(format_value(hist.lo + from * (hist.hi - hist.lo)));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.small(format_value(hist.lo + to * (hist.hi - hist.lo)))
        });
    });
    if let Some(h) = highlight.filter(|h| Some(h.tensor) == tensor) {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(format!("Highlighted: {} … {}", format_value(h.lo), format_value(h.hi)))
                    .small()
                    .color(yellow),
            );
            if ui.small_button("Clear").clicked() {
                *highlight = None;
            }
        });
    }
    let outside = hist.below + hist.above;
    let mut note = what.to_string();
    note += " in a sample of the weights; orange lines mark the colour scale at one weight per pixel.";
    if outside > 0 {
        note += &format!(" {outside} sampled values lie outside the plotted range.");
    }
    note += " Scroll to zoom, drag to move, double-click to see it all.";
    if tensor.is_some() {
        note += " Click a bar to highlight the weights with those values.";
    }
    ui.add(egui::Label::new(RichText::new(note).weak().small()).wrap());
}
