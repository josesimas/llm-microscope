//! The application window: menu, panels, canvas and the glue between them.

mod canvas;
mod panels;
mod run;

use canvas::{Canvas, ViewSettings};
use llm_microscope::layout::{self, Layout};
use llm_microscope::mapping::{self, Colormap, Display, Mapping};
use llm_microscope::pyramid::{Aggregate, TensorStats, TileStore, ViewMode};
use llm_microscope::source::Model;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Model-wide statistics with the progress signature they were computed at.
type Pooled = (u64, Option<Arc<TensorStats>>);

/// An opened model with everything derived from it.
pub struct Doc {
    pub model: Arc<Model>,
    pub store: TileStore,
    pub layout: Layout,
    pub path: PathBuf,
    /// File of the model this one is compared with.
    pub reference_path: Option<PathBuf>,
    opened: Instant,
    /// Model-wide statistics, recomputed when more tensors have reported theirs.
    pooled: Mutex<HashMap<ViewMode, Pooled>>,
}

impl Doc {
    fn open(
        path: &Path,
        reference: Option<(PathBuf, Arc<Model>)>,
        cache_root: &Path,
        ctx: &egui::Context,
        background: bool,
    ) -> anyhow::Result<Self> {
        let model = Arc::new(Model::open(path)?);
        let layout = layout::layout(&model);
        let ctx = ctx.clone();
        let (reference_path, reference) = reference.unzip();
        let store = TileStore::with_reference(
            model.clone(),
            reference,
            cache_root.to_owned(),
            Box::new(move || ctx.request_repaint()),
        );
        store.set_background(background);
        Ok(Self {
            model,
            store,
            layout,
            path: path.to_owned(),
            reference_path,
            opened: Instant::now(),
            pooled: Mutex::new(HashMap::new()),
        })
    }

    /// Statistics of all tensors together, for the model-wide colour scale.
    pub fn pooled_stats(&self, mode: ViewMode) -> Option<Arc<TensorStats>> {
        let signature = self.store.stats_version();
        let mut cache = self.pooled.lock().unwrap();
        if let Some((sig, stats)) = cache.get(&mode)
            && *sig == signature
        {
            return stats.clone();
        }
        let parts: Vec<(u64, Arc<TensorStats>)> = self
            .model
            .tensors
            .iter()
            .enumerate()
            .filter(|(_, t)| t.drawable() && (mode != ViewMode::Codes || t.dtype.is_quantized()))
            .filter_map(|(i, t)| Some((t.count, self.store.stats(i as u32, mode)?)))
            .collect();
        let stats = if parts.is_empty() {
            None
        } else {
            let refs: Vec<(u64, &TensorStats)> = parts.iter().map(|(n, s)| (*n, s.as_ref())).collect();
            Some(Arc::new(mapping::pool(&refs)))
        };
        cache.insert(mode, (signature, stats.clone()));
        stats
    }
}

#[derive(Clone, Default, serde::Serialize, serde::Deserialize)]
#[serde(default)]
struct Settings {
    mapping: Mapping,
    view: ViewSettings,
    recent: Vec<String>,
    hide_run_panel: bool,
    background_build: Option<bool>,
}

/// Command-line options.
#[derive(Default)]
pub struct Options {
    pub path: Option<PathBuf>,
    pub sample: bool,
    /// A second model to compare the first with.
    pub compare: Option<PathBuf>,
    /// Open the sample model compared with its changed copy.
    pub sample_diff: bool,
    /// Save a picture of the window to this file once everything has loaded, then quit.
    pub screenshot: Option<PathBuf>,
    /// Fit the first tensor whose name contains this text.
    pub select: Option<String>,
    pub zoom: Option<f64>,
    pub display: Option<String>,
    pub aggregate: Option<String>,
    pub colormap: Option<String>,
    /// Run this prompt through the model once it is open.
    pub prompt: Option<String>,
    pub new_tokens: Option<usize>,
    /// With `prompt`: select this token instead of the last one.
    pub token: Option<usize>,
    /// With `screenshot`: wait until every tensor's zoom levels are built.
    pub wait_build: bool,
}

struct Shot {
    path: PathBuf,
    quiet_frames: u32,
    requested: bool,
    done: Arc<AtomicBool>,
}

pub struct App {
    doc: Option<Doc>,
    canvas: Canvas,
    runner: run::Runner,
    settings: Settings,
    last_mapping: Mapping,
    mapping_gen: u64,
    selected: Option<u32>,
    search: String,
    error: Option<String>,
    /// A problem that did not close the model, shown in the status bar.
    notice: Option<String>,
    cache_root: PathBuf,
    cache_size: Option<u64>,
    options: Options,
    shot: Option<Shot>,
    export_requested: bool,
    export_result: Arc<Mutex<Option<String>>>,
}

const SETTINGS_KEY: &str = "settings";

impl App {
    pub fn new(cc: &eframe::CreationContext<'_>, mut options: Options) -> Self {
        cc.egui_ctx.set_theme(egui::Theme::Dark);
        let mut settings: Settings = cc.storage.and_then(|s| eframe::get_value(s, SETTINGS_KEY)).unwrap_or_default();
        let cache_root = directories::ProjectDirs::from("", "", "llm-microscope")
            .map(|d| d.cache_dir().join("pyramids"))
            .unwrap_or_else(|| std::env::temp_dir().join("llm-microscope-cache"));

        let scripted = options.screenshot.is_some();
        if scripted {
            // Scripted runs start from defaults so that their pictures are reproducible.
            settings.mapping = Mapping::default();
            settings.view = ViewSettings::default();
        }
        if let Some(a) = &options.aggregate {
            settings.mapping.aggregate = match a.as_str() {
                "rms" => Aggregate::Rms,
                "maxabs" => Aggregate::MaxAbs,
                "min" => Aggregate::Min,
                "max" => Aggregate::Max,
                "range" => Aggregate::Range,
                _ => Aggregate::Mean,
            };
        }
        if let Some(c) = &options.colormap {
            settings.mapping.colormap = match c.as_str() {
                "bluered" => Colormap::BlueRed,
                "viridis" => Colormap::Viridis,
                "inferno" => Colormap::Inferno,
                _ => Colormap::Grey,
            };
        }
        let shot = options.screenshot.take().map(|path| Shot {
            path,
            quiet_frames: 0,
            requested: false,
            done: Arc::new(AtomicBool::new(false)),
        });

        let mut app = Self {
            doc: None,
            canvas: Canvas::default(),
            runner: run::Runner::default(),
            last_mapping: settings.mapping,
            settings,
            mapping_gen: 0,
            selected: None,
            search: String::new(),
            error: None,
            notice: None,
            cache_root,
            cache_size: None,
            options,
            shot,
            export_requested: false,
            export_result: Arc::new(Mutex::new(None)),
        };
        if app.options.sample_diff {
            app.open_sample_comparison(&cc.egui_ctx);
        } else if app.options.sample {
            app.open_sample(&cc.egui_ctx);
        } else if let Some(p) = app.options.path.clone() {
            app.open(&p, &cc.egui_ctx);
        }
        if let Some(p) = app.options.compare.clone() {
            app.compare(Some(&p), &cc.egui_ctx);
        }
        if let (Some(prompt), Some(doc)) = (app.options.prompt.clone(), &app.doc) {
            app.runner.prompt = prompt;
            app.runner.new_tokens = app.options.new_tokens.unwrap_or(app.runner.new_tokens).min(run::MAX_NEW_TOKENS);
            app.runner.start(doc.model.clone(), &cc.egui_ctx);
        }
        if let Some(d) = &app.options.display {
            app.settings.mapping.display = match d.as_str() {
                "rgb" => Display::RgbTriples,
                "codes" => Display::Codes,
                "diff" => Display::Diff,
                _ => Display::Values,
            };
        }
        app.last_mapping = app.settings.mapping;
        app
    }

    fn open(&mut self, path: &Path, ctx: &egui::Context) {
        self.load(path, None, ctx);
    }

    /// Compares the open model with the one in `reference`, or stops comparing. The view
    /// stays where it is.
    fn compare(&mut self, reference: Option<&Path>, ctx: &egui::Context) {
        let Some(path) = self.doc.as_ref().map(|d| d.path.clone()) else { return };
        let reference = match reference.map(|p| Model::open(p).map(|m| (p.to_owned(), Arc::new(m)))) {
            Some(Ok(r)) => Some(r),
            Some(Err(e)) => {
                self.notice = Some(format!("Cannot compare: {e:#}"));
                return;
            }
            None => None,
        };
        // Nothing to keep while the first view is still waiting to be fitted.
        let settled = !self.canvas.fit_all && self.canvas.fit_tensor.is_none();
        let (camera, selected) = (self.canvas.camera, self.selected);
        let mut runner = std::mem::take(&mut self.runner);
        runner.stop();
        self.load(&path, reference, ctx);
        // The model itself is the same file, so the prompt stays; its results do not.
        self.runner.prompt = runner.prompt;
        self.runner.new_tokens = runner.new_tokens;
        self.runner.chat = runner.chat;
        if self.doc.is_some() && settled {
            self.canvas.camera = camera;
            self.canvas.fit_all = false;
            self.canvas.fit_tensor = None;
            self.selected = selected;
        }
    }

    fn compare_dialog(&mut self, ctx: &egui::Context) {
        let picked = rfd::FileDialog::new()
            .set_title("Compare with")
            .add_filter("Model weights", &["safetensors", "gguf"])
            .add_filter("All files", &["*"])
            .pick_file();
        if let Some(p) = picked {
            self.compare(Some(&p), ctx);
        }
    }

    fn open_sample_comparison(&mut self, ctx: &egui::Context) {
        self.open_sample(ctx);
        match llm_microscope::sample::write_variant_to_temp() {
            Ok(p) => self.compare(Some(&p), ctx),
            Err(e) => self.error = Some(format!("cannot write the sample model: {e:#}")),
        }
    }

    fn load(&mut self, path: &Path, reference: Option<(PathBuf, Arc<Model>)>, ctx: &egui::Context) {
        let background = self.settings.background_build.unwrap_or(true);
        // Drop the old model first so that its worker threads stop.
        self.doc = None;
        self.canvas.clear();
        self.selected = None;
        self.notice = None;
        self.runner.reset();
        match Doc::open(path, reference, &self.cache_root, ctx, background) {
            Ok(doc) => {
                self.error = None;
                let text = path.to_string_lossy().into_owned();
                self.settings.recent.retain(|r| r != &text);
                self.settings.recent.insert(0, text);
                self.settings.recent.truncate(10);
                if let Some(needle) = &self.options.select {
                    let found = doc.model.tensors.iter().position(|t| t.name.contains(needle.as_str()));
                    self.selected = found.map(|i| i as u32);
                    self.canvas.fit_tensor = self.selected;
                }
                let mut title = doc.model.display_name();
                match doc.store.reference() {
                    Some(r) => {
                        title += &format!(" − {}", r.model.display_name());
                        self.settings.mapping.display = Display::Diff;
                    }
                    None if self.settings.mapping.display == Display::Diff => {
                        self.settings.mapping.display = Display::Values;
                    }
                    None => {}
                }
                ctx.send_viewport_cmd(egui::ViewportCommand::Title(format!("{title} — LLM Microscope")));
                self.doc = Some(doc);
            }
            Err(e) => self.error = Some(format!("{e:#}")),
        }
    }

    fn open_sample(&mut self, ctx: &egui::Context) {
        match llm_microscope::sample::write_to_temp() {
            Ok(p) => self.open(&p, ctx),
            Err(e) => self.error = Some(format!("cannot write the sample model: {e:#}")),
        }
    }

    fn open_dialog(&mut self, ctx: &egui::Context) {
        let picked = rfd::FileDialog::new()
            .add_filter("Model weights", &["safetensors", "gguf"])
            .add_filter("All files", &["*"])
            .pick_file();
        if let Some(p) = picked {
            self.open(&p, ctx);
        }
    }

    fn clear_cache(&mut self, ctx: &egui::Context) {
        // Cache files of the open model are in use; close it, clear, and open it again.
        let reopen = self.doc.take().map(|d| (d.path, d.reference_path));
        self.canvas.clear();
        if self.cache_root.exists()
            && let Err(e) = std::fs::remove_dir_all(&self.cache_root)
        {
            self.error = Some(format!("could not remove all cache files: {e}"));
        }
        self.cache_size = None;
        if let Some((p, reference)) = reopen {
            let display = self.settings.mapping.display;
            self.open(&p, ctx);
            self.compare(reference.as_deref(), ctx);
            self.settings.mapping.display = display;
        }
    }

    fn keyboard(&mut self, ctx: &egui::Context) {
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        let Some(doc) = &self.doc else { return };
        use egui::Key;
        let (mut pan, mut zoom, mut fit, mut one, mut escape) = (egui::Vec2::ZERO, 1.0f64, false, false, false);
        let mut token = 0i64;
        ctx.input(|i| {
            let step = if i.modifiers.shift { 400.0 } else { 80.0 };
            for (key, d) in [
                (Key::ArrowLeft, egui::vec2(step, 0.0)),
                (Key::ArrowRight, egui::vec2(-step, 0.0)),
                (Key::ArrowUp, egui::vec2(0.0, step)),
                (Key::ArrowDown, egui::vec2(0.0, -step)),
            ] {
                if i.key_pressed(key) {
                    pan += d;
                }
            }
            if i.key_pressed(Key::Plus) || i.key_pressed(Key::Equals) {
                zoom *= 1.5;
            }
            if i.key_pressed(Key::Minus) {
                zoom /= 1.5;
            }
            fit = i.key_pressed(Key::F) || i.key_pressed(Key::Home);
            one = i.key_pressed(Key::Num1);
            token = i.key_pressed(Key::CloseBracket) as i64 - i.key_pressed(Key::OpenBracket) as i64;
            escape = i.key_pressed(Key::Escape);
        });
        if pan != egui::Vec2::ZERO {
            self.canvas.camera.pan_pixels(pan.x as f64, pan.y as f64);
        }
        if zoom != 1.0 {
            self.canvas.zoom_by(doc, zoom);
        }
        if fit {
            match self.selected {
                Some(t) => self.canvas.fit_tensor = Some(t),
                None => self.canvas.fit_all = true,
            }
        }
        if one {
            let factor = 1.0 / self.canvas.camera.zoom;
            self.canvas.zoom_by(doc, factor);
        }
        if escape {
            self.selected = None;
        }
        if token != 0 {
            self.runner.step_selection(token);
        }
    }

    /// Drives `--screenshot`: waits until the view has settled, saves it and closes the window.
    fn scripted_shot(&mut self, ctx: &egui::Context) {
        let Some(shot) = &mut self.shot else { return };
        if shot.done.load(Ordering::Relaxed) {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }
        ctx.request_repaint();
        if shot.requested {
            return;
        }
        let Some(doc) = &self.doc else {
            if self.error.is_some() {
                eprintln!("error: {}", self.error.as_deref().unwrap_or(""));
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
            return;
        };
        if let Some(z) = self.options.zoom.take() {
            if !self.canvas.fit_all && self.canvas.fit_tensor.is_none() {
                self.canvas.camera.zoom = z;
            } else {
                self.options.zoom = Some(z);
            }
        }
        if self.runner.busy() {
            return;
        }
        if let Some(t) = self.options.token.take() {
            self.runner.step_selection(i64::MIN / 2);
            self.runner.step_selection(t as i64);
            return;
        }
        let p = doc.store.progress();
        let info = self.canvas.info;
        let built = !self.options.wait_build || p.built >= p.total;
        // Contributions are drawn from samples when zoomed out; those never become exact.
        let sampled_ok = self.settings.mapping.display == Display::Contribution;
        let settled = built
            && info.missing_tiles == 0
            && !info.pending_uploads
            && (info.preview_tiles == 0 || sampled_ok)
            && p.stats_done >= p.total;
        shot.quiet_frames = if settled { shot.quiet_frames + 1 } else { 0 };
        let timed_out = doc.opened.elapsed().as_secs() > if self.options.wait_build { 3600 } else { 90 };
        if shot.quiet_frames >= 8 || timed_out {
            shot.requested = true;
            let (path, done) = (shot.path.clone(), shot.done.clone());
            ctx.request_screenshot(move |image| {
                if let Err(e) = save_png(&path, &image) {
                    eprintln!("cannot save {}: {e:#}", path.display());
                }
                done.store(true, Ordering::Relaxed);
            });
        }
    }

    fn export_view(&mut self, ctx: &egui::Context) {
        let Some(path) =
            rfd::FileDialog::new().add_filter("PNG image", &["png"]).set_file_name("weights.png").save_file()
        else {
            return;
        };
        let rect = self.canvas.rect;
        let ppp = ctx.pixels_per_point();
        let result = self.export_result.clone();
        let ctx2 = ctx.clone();
        ctx.request_screenshot(move |image| {
            let region = image.region(&rect, Some(ppp));
            let message = match save_png(&path, &region) {
                Ok(()) => format!("Saved {}", path.display()),
                Err(e) => format!("Could not save {}: {e:#}", path.display()),
            };
            *result.lock().unwrap() = Some(message);
            ctx2.request_repaint();
        });
    }
}

fn save_png(path: &Path, image: &egui::ColorImage) -> anyhow::Result<()> {
    let [w, h] = image.resolution();
    let buffer = image::RgbaImage::from_raw(w as u32, h as u32, image.as_raw().to_vec())
        .ok_or_else(|| anyhow::anyhow!("screenshot has an unexpected size"))?;
    buffer.save(path)?;
    Ok(())
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();

        let dropped: Option<PathBuf> = ctx
            .input(|i| i.raw.dropped_files.first().map(|f| f.path().to_owned()).filter(|p| !p.as_os_str().is_empty()));
        if let Some(p) = dropped {
            self.open(&p, &ctx);
        }
        self.keyboard(&ctx);
        if self.settings.mapping.display == Display::Diff
            && self.doc.as_ref().is_none_or(|d| d.store.reference().is_none())
        {
            self.settings.mapping.display = Display::Values;
        }
        if let Some(doc) = &self.doc {
            self.runner.apply(doc, &mut self.settings.mapping);
        }
        if self.settings.mapping.display == Display::Contribution
            && self.doc.as_ref().is_none_or(|d| d.store.activations().is_none())
        {
            self.settings.mapping.display = Display::Values;
        }
        if self.settings.mapping != self.last_mapping {
            self.last_mapping = self.settings.mapping;
            self.mapping_gen += 1;
        }
        if self.export_requested {
            self.export_requested = false;
            self.export_view(&ctx);
        }

        egui::Panel::top("menu").show(ui, |ui| self.menu(ui));
        egui::Panel::bottom("status").show(ui, |ui| self.status(ui));
        if self.doc.is_some() {
            egui::Panel::left("tensors").default_size(290.0).show(ui, |ui| self.tensor_list(ui));
            egui::Panel::right("inspector").default_size(310.0).show(ui, |ui| self.inspector(ui));
            if !self.settings.hide_run_panel
                && let Some(doc) = &self.doc
            {
                egui::Panel::bottom("run").show(ui, |ui| self.runner.ui(ui, doc));
            }
        }
        egui::CentralPanel::no_frame().show(ui, |ui| match &self.doc {
            Some(doc) => self.canvas.show(
                ui,
                doc,
                &self.settings.mapping,
                self.mapping_gen,
                &self.settings.view,
                &mut self.selected,
            ),
            None => self.welcome(ui),
        });

        self.scripted_shot(&ctx);
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        if self.shot.is_none() {
            eframe::set_value(storage, SETTINGS_KEY, &self.settings);
        }
    }
}
