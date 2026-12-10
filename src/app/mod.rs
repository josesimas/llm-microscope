//! The application window: menu, panels, canvas and the glue between them.

mod canvas;
mod export;
mod insight;
mod panels;
mod run;
mod scene;
mod video;

use canvas::{Canvas, ViewSettings};
use llm_microscope::layout::{self, Arrangement, Layout};
use llm_microscope::mapping::{self, Colormap, Display, Mapping};
use llm_microscope::pyramid::{Aggregate, Geom, TensorStats, TileStore, View, ViewMode, WHOLE, disc_of, wound};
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
    pub store: Arc<TileStore>,
    /// Where the weights are drawn.
    pub layout: Layout,
    /// The layout by block, which the tensor list follows whatever is drawn.
    pub logical: Layout,
    pub arrangement: Arrangement,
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
        let store = Arc::new(store);
        store.set_background(background);
        Ok(Self {
            model,
            store,
            logical: layout.clone(),
            layout,
            arrangement: Arrangement::Logical,
            path: path.to_owned(),
            reference_path,
            opened: Instant::now(),
            pooled: Mutex::new(HashMap::new()),
        })
    }

    /// Places the weights anew.
    pub fn rearrange(&mut self, arrangement: Arrangement) {
        self.layout = match arrangement {
            Arrangement::Logical => self.logical.clone(),
            other => layout::arrange(&self.model, other),
        };
        self.arrangement = arrangement;
        self.store.set_wrap(self.layout.wrap);
        self.pooled.lock().unwrap().clear();
    }

    /// The view of a tensor (or of all weights together) in the current arrangement.
    pub fn view(&self, tensor: u32, mode: ViewMode) -> View {
        let wrap = match self.layout.all {
            _ if let Some(band) = self.layout.disc(tensor) => band.rows as u32,
            Some((_, width)) if tensor >= WHOLE => width,
            _ => self.layout.wrap,
        };
        View { tensor, mode, wrap }
    }

    /// The geometry of a view, and whether its tiles can be asked for yet.
    pub fn geom(&self, view: View) -> Option<(Geom, bool)> {
        match self.model.tensors.get(view.tensor as usize) {
            Some(meta) => Some((Geom::of(meta, view), true)),
            None => self.store.sorted_geom(view),
        }
    }

    /// What a tensor is called on the canvas.
    pub fn title(&self, tensor: u32) -> String {
        match self.model.tensors.get(tensor as usize) {
            Some(meta) => format!("{}  ·  {}  ·  {}", meta.name, meta.shape_string(), meta.dtype.name()),
            None => match wound(tensor) {
                _ if let Some(group) = disc_of(tensor).and_then(|g| self.layout.groups.get(g)) => {
                    format!("{}  ·  all its weights, in a round spiral", group.label)
                }
                Some((round, back)) => format!(
                    "All weights, in a {} spiral from the {} in the file",
                    if round { "round" } else { "square" },
                    if back { "last" } else { "first" }
                ),
                None => "All weights, sorted by value".to_string(),
            },
        }
    }

    /// A title and an explanation of group `index` of the layout, for the label that opens when
    /// the name of a block is clicked.
    pub fn explain(&self, what: canvas::Explained) -> Option<(String, String)> {
        let index = match what {
            canvas::Explained::Group(index) => index,
            // The rectangle of all weights in order of value is explained as its group.
            canvas::Explained::Tensor(t) if (t as usize) >= self.model.tensors.len() => disc_of(t).unwrap_or(0),
            canvas::Explained::Tensor(t) => return llm_microscope::explain::explain_tensor(&self.model, t),
        };
        let group = self.layout.groups.get(index)?;
        Some(match self.arrangement {
            Arrangement::Logical => llm_microscope::explain::explain(&self.model, group),
            Arrangement::Physical => (
                "All tensors, in file order".to_string(),
                "Every tensor of the model, one under the other in the order they are stored in the file. Each is \
                 laid out in rows as wide as this rectangle, so it no longer has the shape of its matrix. Blocks \
                 are not kept apart here; switch Arrangement to Logical to see them."
                    .to_string(),
            ),
            Arrangement::Sorted => (
                "All weights, sorted by value".to_string(),
                "Every weight of the model in one rectangle, from the smallest at the top left to the largest at \
                 the bottom right. It shows how the values are spread over the whole model; which tensor a weight \
                 belongs to is not kept."
                    .to_string(),
            ),
            Arrangement::Spiral => (
                "All weights, in a square spiral".to_string(),
                "Every weight of the model in the order of the file, wound into a square spiral: the first weight \
                 is in the middle, and the others go round it ring after ring, anticlockwise, so the last tensor of \
                 the file is the outermost band. Point at a weight to see which tensor it belongs to."
                    .to_string(),
            ),
            Arrangement::RoundSpiral => (
                "All weights, in a round spiral".to_string(),
                "Every weight of the model in the order of the file, wound into a disc: the first weight is in the \
                 middle, and the others go round it in rings one weight thick, anticlockwise from the right, so the \
                 last tensor of the file is the outermost ring. Point at a weight to see which tensor it belongs to."
                    .to_string(),
            ),
            Arrangement::Stacked => return Some(llm_microscope::explain::explain(&self.model, group)),
            Arrangement::SpiralHelix => (
                "All weights, in a square spiral that climbs".to_string(),
                "Every weight of the model in the order of the file, wound into a square spiral that descends as it \
                 winds: the first weight is the top of the pyramid, and the others go round it ring after ring, \
                 anticlockwise, each turn a step lower, so the last tensor of the file is the band at the foot. \
                 Spacing sets how steep it is. Point at a weight to see which tensor it belongs to."
                    .to_string(),
            ),
            Arrangement::RoundHelix => (
                "All weights, in a round spiral that climbs".to_string(),
                "Every weight of the model in the order of the file, wound into a round spiral that descends as it \
                 winds, like a helix on a cone: the first weight is the tip, and the others go round it in rings \
                 one weight thick, anticlockwise, each turn a step lower, so the last tensor of the file is the \
                 ring at the foot. Spacing sets how steep it is. Point at a weight to see which tensor it belongs to."
                    .to_string(),
            ),
            Arrangement::Coil => (
                "All tensors, in a helix".to_string(),
                "Every tensor of the model in the order of the file, as in the physical arrangement, on one ribbon                  that is coiled around a cylinder like a spring. The rectangle of all tensors is cut into bands, and                  each band follows the one above it along the ribbon, so the first weight of the file is at the top                  and the last at the foot. Through the space between the turns the inside of the far side is seen,                  a little darker. Spacing sets how far apart the turns are. Point at a weight to see which tensor                  it belongs to."
                    .to_string(),
            ),
            Arrangement::Sphere => (
                "All tensors, on a sphere".to_string(),
                "Every tensor of the model in the order of the file, as in the physical arrangement, wrapped around                  a sphere. The width of the rectangle of all tensors goes once around it and its rows go from pole                  to pole, so the first weight of the file is at the top pole, the last at the bottom one, and every                  tensor is a band around the sphere. Every weight has the same share of the surface: towards the                  poles the weights get narrower and taller. Point at a weight to see which tensor it belongs to."
                    .to_string(),
            ),
            // The disc of a group is explained as the group it is made of.
            Arrangement::BlockSpirals | Arrangement::PlantFlat => {
                let (title, text) = llm_microscope::explain::explain(&self.model, self.logical.groups.get(index)?);
                let how = if self.layout.fans.get(index).is_some_and(Option::is_some) {
                    "Here it is one stem of the plant, seen from above and bent like the water of a turning sprinkler. All its weights are wound into one round \
                     spiral in the order of the file, and the spiral is drawn out along the stem: the first weights \
                     are at the root in the middle of the base, the last at the wide end, and each turn of the \
                     spiral lies across the stem. Point at a weight to see which tensor it belongs to."
                } else {
                    "Here all its weights are wound into one round spiral, in the order of the file: the first in \
                     the middle, the last at the rim. Point at a weight to see which tensor it belongs to."
                };
                (title, format!("{text}\n\n{how}"))
            }
            // The base and the stems of a plant are explained as the groups they are made of.
            Arrangement::Plant => {
                let (title, text) = llm_microscope::explain::explain(&self.model, self.logical.groups.get(index)?);
                let how = if self.layout.plant.as_ref().is_some_and(|p| p.base == index) {
                    "It is the largest block, so here it is the base of the plant: all its weights wound into one \
                     round spiral and laid over a slice off the top of a sphere, the first at the top and the last at \
                     the rim, each with the same share of it. The other blocks grow out of its top."
                } else {
                    "Here it is one stem of the plant. All its weights are wound into a tight helix around the stem, \
                     in the order of the file: the first at the root, in the middle of the base, and the last at \
                     the end. The stem widens as it grows, so every weight has the same share of its surface. \
                     Spacing sets how long the stems are. Point at a weight to see which tensor it belongs to."
                };
                (title, format!("{text}\n\n{how}"))
            }
            Arrangement::SpiralBack | Arrangement::RoundSpiralBack => (
                "All weights, in a spiral from the end".to_string(),
                "Every weight of the model wound into a spiral from the end of the file backwards: the last weight \
                 is in the middle, and the ones before it go round it ring after ring, anticlockwise, so the first \
                 tensor of the file is the outermost. Point at a weight to see which tensor it belongs to."
                    .to_string(),
            ),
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
            .filter(|(_, t)| {
                t.drawable() && (!matches!(mode, ViewMode::Codes | ViewMode::Steps) || t.dtype.is_quantized())
            })
            .filter_map(|(i, t)| Some((t.count, self.store.stats(self.view(i as u32, mode))?)))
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
    /// Playback speed of the run panel, in tokens per second.
    run_speed: Option<f32>,
    run_crossfade: Option<bool>,
    run_panel_pinned: Option<bool>,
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
    /// Start in the 3D view.
    pub columns: bool,
    /// Start in the 3D view, with lines instead of columns.
    pub lines: bool,
    /// In 3D, where the light comes from: the angle around the scene and the angle above
    /// level, in degrees.
    pub light: Option<(f32, f32)>,
    /// In 3D, the light turns with the camera.
    pub light_follows: bool,
    /// In 3D, how strongly the light shades, 1 being the usual.
    pub shading: Option<f32>,
    /// `dark`, `white` or `sweep`.
    pub background: Option<String>,
    /// `logical`, `physical` or `sorted`.
    pub arrangement: Option<String>,
    /// Open the explanation of the block with this name.
    pub explain: Option<String>,
    /// Open the Analysis window on the tab with this name.
    pub analysis: Option<String>,
    /// With `analysis`: the token to look up in the embedding map.
    pub find: Option<String>,
    /// With `analysis`: block and number of the neuron to trace.
    pub neuron: Option<(usize, usize)>,
    /// With `select`: pick out the weights of that tensor between these two values.
    pub highlight: Option<(f32, f32)>,
    /// With `prompt`: save the walk through the tokens as a video to this file, then quit.
    pub video: Option<PathBuf>,
    /// Save one turn of the 3D view as a video to this file, then quit.
    pub turn: Option<PathBuf>,
    /// With `turn`: how many seconds the turn takes.
    pub turn_seconds: Option<f32>,
    /// With `turn`: do not save a GIF beside the video.
    pub turn_no_gif: bool,
    /// With `screenshot`: wait until every tensor's zoom levels are built.
    pub wait_build: bool,
    /// Save a large picture of the flat view to this file once everything has loaded, then quit.
    pub export: Option<PathBuf>,
    /// With `export`: the width of the picture in pixels.
    pub export_width: Option<u32>,
    /// With `export`: the whole picture instead of the part in the window.
    pub export_whole: bool,
    /// With `export`: leave the background transparent.
    pub export_transparent: bool,
}

struct Shot {
    /// A large picture instead of one of the window.
    large: Option<export::Dialog>,
    path: PathBuf,
    quiet_frames: u32,
    requested: bool,
    done: Arc<AtomicBool>,
}

pub struct App {
    doc: Option<Doc>,
    canvas: Canvas,
    scene: scene::Scene,
    runner: run::Runner,
    analysis: insight::Analysis,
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
    /// The window that asks how large a picture to export, while it is open.
    export_dialog: Option<export::Dialog>,
    /// The large picture being drawn.
    export_job: Option<export::Job>,
    /// Values of the selected tensor picked out in the picture, chosen in its distribution chart.
    highlight: Option<mapping::Highlight>,
    /// The video being recorded.
    video: Option<video::Recording>,
    /// The part of the window a video shows: everything between the menu and the status bar.
    video_area: egui::Rect,
    /// Close the window when the video is finished (`--video`, `--turn`).
    quit_after_video: bool,
    /// Set when the user asks for a video of a turn of the 3D view.
    turn_requested: bool,
    /// How many seconds a turn of the 3D view takes in its video.
    turn_seconds: f32,
    /// Whether a GIF for the web is saved beside the video of a turn.
    turn_gif: bool,
}

const SETTINGS_KEY: &str = "settings";

impl App {
    pub fn new(cc: &eframe::CreationContext<'_>, mut options: Options) -> Self {
        cc.egui_ctx.set_theme(egui::Theme::Dark);
        let mut settings: Settings = cc.storage.and_then(|s| eframe::get_value(s, SETTINGS_KEY)).unwrap_or_default();
        let cache_root = directories::ProjectDirs::from("", "", "llm-microscope")
            .map(|d| d.cache_dir().join("pyramids"))
            .unwrap_or_else(|| std::env::temp_dir().join("llm-microscope-cache"));

        let scripted = options.screenshot.is_some() || options.export.is_some();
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
                "rgb" => Colormap::Rgb,
                name => {
                    let plain = |s: &str| s.to_lowercase().replace(|c: char| !c.is_ascii_alphanumeric(), "");
                    let found = Colormap::ALL.into_iter().find(|m| plain(m.label()).starts_with(&plain(name)));
                    found.unwrap_or(Colormap::Grey)
                }
            };
        }
        let large = options.export.is_some().then(|| export::Dialog {
            width: options.export_width.unwrap_or(8000).clamp(export::MIN_WIDTH, export::MAX_WIDTH),
            whole: options.export_whole,
            transparent: options.export_transparent,
        });
        let shot = options.export.take().or(options.screenshot.take()).map(|path| Shot {
            large,
            path,
            quiet_frames: 0,
            requested: false,
            done: Arc::new(AtomicBool::new(false)),
        });

        let mut app = Self {
            doc: None,
            canvas: Canvas::default(),
            scene: scene::Scene::default(),
            runner: run::Runner::default(),
            analysis: insight::Analysis::default(),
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
            export_dialog: None,
            export_job: None,
            highlight: None,
            video: None,
            video_area: egui::Rect::NOTHING,
            quit_after_video: false,
            turn_requested: false,
            turn_seconds: 12.0,
            turn_gif: true,
        };
        if let Some(speed) = app.settings.run_speed.filter(|s| s.is_finite() && *s > 0.0) {
            app.runner.speed = speed;
        }
        // A scripted screenshot must not catch a fade half way.
        app.runner.crossfade = app.shot.is_none() && app.settings.run_crossfade.unwrap_or(true);
        app.quit_after_video = app.options.video.is_some() || app.options.turn.is_some();
        app.turn_gif = !app.options.turn_no_gif;
        if let Some(seconds) = app.options.turn_seconds {
            app.turn_seconds = seconds.clamp(1.0, 120.0);
        }
        // Scripted runs of a prompt always show the panel.
        app.runner.pinned = app.settings.run_panel_pinned.unwrap_or(true) || app.options.prompt.is_some();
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
        if app.options.columns {
            app.settings.view.columns = true;
        }
        if app.options.lines {
            app.settings.view.columns = true;
            app.settings.view.lines = true;
        }
        if let Some((turn, rise)) = app.options.light {
            app.settings.view.light_turn = turn.rem_euclid(360.0);
            app.settings.view.light_rise = rise.clamp(0.0, 90.0);
        }
        if app.options.light_follows {
            app.settings.view.light_follows = true;
        }
        if let Some(shading) = app.options.shading {
            app.settings.view.shading = shading.clamp(0.0, 3.0);
        }
        if let Some(a) = &app.options.arrangement {
            app.settings.view.arrangement = Arrangement::named(a).unwrap_or_default();
        }
        if let Some(b) = &app.options.background {
            app.settings.view.background = match b.as_str() {
                "white" => canvas::Background::White,
                "sweep" => canvas::Background::Sweep,
                _ => canvas::Background::Dark,
            };
        }
        if let Some(d) = &app.options.display {
            if d == "rgb" {
                app.settings.mapping.colormap = Colormap::Rgb;
            }
            app.settings.mapping.display = match d.as_str() {
                "codes" => Display::Codes,
                "steps" => Display::Steps,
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
        self.runner.speed = runner.speed;
        self.runner.crossfade = runner.crossfade;
        self.runner.pinned = runner.pinned;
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
        self.scene.clear();
        self.selected = None;
        self.notice = None;
        self.runner.reset();
        self.analysis.reset();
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
                    if let (Some(tensor), Some((lo, hi))) = (self.selected, self.options.highlight) {
                        self.highlight = Some(mapping::Highlight { tensor, lo, hi });
                    }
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
                ctx.send_viewport_cmd(egui::ViewportCommand::Title(format!("LLM Microscope — {title}")));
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
        self.scene.clear();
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
        let mut neuron = false;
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
            neuron = i.key_pressed(Key::N);
        });
        if neuron
            && let Some(h) = &self.canvas.hover
            && let Some((block, n)) = self.runner.engine().and_then(|e| e.neuron_at(h.tensor, h.row, h.col))
        {
            self.analysis.trace_neuron(block, n);
        }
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
        if self.runner.playing() {
            self.runner.step_selection(i64::MAX / 2);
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
            && !self.analysis.busy()
            && p.stats_done >= p.total;
        shot.quiet_frames = if settled { shot.quiet_frames + 1 } else { 0 };
        let timed_out = doc.opened.elapsed().as_secs() > if self.options.wait_build { 3600 } else { 90 };
        if shot.quiet_frames >= 8 || timed_out {
            shot.requested = true;
            let (path, done) = (shot.path.clone(), shot.done.clone());
            if let Some(dialog) = shot.large {
                self.start_export(ctx, dialog, path);
                return;
            }
            ctx.request_screenshot(move |image| {
                if let Err(e) = save_png(&path, &image) {
                    eprintln!("cannot save {}: {e:#}", path.display());
                }
                done.store(true, Ordering::Relaxed);
            });
        }
    }

    /// Starts recording the walk through the tokens. Asks for the file unless one is given.
    fn start_video(&mut self, ctx: &egui::Context, path: Option<PathBuf>) {
        let total = self.runner.token_count();
        if self.video.is_some() || total == 0 {
            return;
        }
        if !video::available() {
            *self.export_result.lock().unwrap() =
                Some("Exporting a video needs ffmpeg: install it and make sure it is on the PATH".into());
            return;
        }
        let Some(path) = path.or_else(|| {
            rfd::FileDialog::new().add_filter("MP4 video", &["mp4"]).set_file_name("tokens.mp4").save_file()
        }) else {
            return;
        };
        *self.export_result.lock().unwrap() = None;
        let ctx = ctx.clone();
        self.video = Some(video::Recording::start(
            path,
            total,
            self.runner.seconds_per_token(),
            self.runner.play_fade(),
            move || ctx.request_repaint(),
        ));
        self.runner.select(0);
    }

    /// Starts recording one turn of the 3D view, from where it is turned to now. Asks for the
    /// file unless one is given.
    fn start_turn(&mut self, ctx: &egui::Context, path: Option<PathBuf>) {
        if self.video.is_some() || self.doc.is_none() || !self.settings.view.three_d() {
            return;
        }
        if !video::available() {
            *self.export_result.lock().unwrap() =
                Some("Exporting a video needs ffmpeg: install it and make sure it is on the PATH".into());
            return;
        }
        let Some(path) = path
            .or_else(|| rfd::FileDialog::new().add_filter("MP4 video", &["mp4"]).set_file_name("turn.mp4").save_file())
        else {
            return;
        };
        *self.export_result.lock().unwrap() = None;
        let ctx = ctx.clone();
        let frames = video::turn_frames(self.turn_seconds);
        let (from, gif) = (self.scene.yaw(), self.turn_gif);
        self.video = Some(video::Recording::start_turn(path, frames, from, gif, move || ctx.request_repaint()));
    }

    /// Drives a video recording: shows one token after the other, or the 3D view turned a
    /// little further each time, and photographs each.
    fn record(&mut self, ctx: &egui::Context) {
        if std::mem::take(&mut self.runner.want_video) {
            self.start_video(ctx, None);
        }
        if std::mem::take(&mut self.turn_requested) {
            self.start_turn(ctx, None);
        }
        if self.options.turn.is_some() {
            ctx.request_repaint();
            let fitted = !self.canvas.fit_all && self.canvas.fit_tensor.is_none();
            if self.doc.is_none() && self.error.is_none() {
                // Still opening the model.
            } else if self.doc.is_none() || !self.settings.view.three_d() {
                eprintln!("--turn needs a model and a view in 3D: an arrangement in 3D, or --3d");
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                self.options.turn = None;
            } else if fitted && !self.runner.busy() {
                let path = self.options.turn.take();
                self.start_turn(ctx, path);
                if self.video.is_none() {
                    eprintln!("{}", self.export_result.lock().unwrap().clone().unwrap_or_default());
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
            }
        }
        if self.options.video.is_some() {
            ctx.request_repaint();
            let fitted = !self.canvas.fit_all && self.canvas.fit_tensor.is_none();
            if self.doc.is_none() || self.options.prompt.is_none() {
                eprintln!("--video needs a model and --prompt");
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                self.options.video = None;
            } else if fitted && !self.runner.busy() && self.runner.token_count() > 0 {
                let path = self.options.video.take();
                self.start_video(ctx, path);
                if self.video.is_none() {
                    eprintln!("{}", self.export_result.lock().unwrap().clone().unwrap_or_default());
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
            }
        }
        let Some(recording) = &mut self.video else { return };
        ctx.request_repaint();
        if self.doc.is_none() || self.runner.busy() || ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            recording.cancel();
        }
        // A turn is of the 3D view: it ends when the view is made flat.
        if recording.turn.is_some() && !self.settings.view.three_d() {
            recording.cancel();
        }
        let info = self.canvas.info;
        let turn = recording.turn;
        let shown = match turn {
            Some(_) => true,
            None => self.runner.showing() == Some(recording.token),
        };
        let settled = shown && info.missing_tiles == 0 && info.waiting_scale == 0 && !info.pending_uploads;
        match recording.advance(settled) {
            video::Next::Wait => {}
            video::Next::Select(token) => match turn {
                Some(from) => self.scene.set_yaw(from + video::turn_angle(token, recording.total)),
                None => self.runner.select(token),
            },
            video::Next::Capture(sink) => {
                // A turn shows the 3D view alone, the walk through the tokens the panels too.
                let area = if turn.is_some() { self.canvas.rect } else { self.video_area };
                let ppp = ctx.pixels_per_point();
                ctx.request_screenshot(move |image| {
                    let part = image.region(&area, Some(ppp));
                    let [w, h] = part.resolution();
                    sink.send(video::Frame { w, h, rgba: part.as_raw().to_vec() });
                });
            }
            video::Next::Finished(message) => {
                self.video = None;
                // Back to where the turn started, also when it was cancelled half-way.
                if let Some(from) = turn {
                    self.scene.set_yaw(from);
                }
                if self.quit_after_video {
                    eprintln!("{message}");
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
                *self.export_result.lock().unwrap() = Some(message);
            }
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

impl App {
    /// The part of the layout a large picture shows.
    fn export_area(&self, doc: &Doc, dialog: &export::Dialog) -> layout::Rect64 {
        if dialog.whole {
            doc.layout.bounds
        } else {
            let rect = self.canvas.rect;
            self.canvas.camera.visible(rect.width() as f64, rect.height() as f64)
        }
    }

    /// Starts drawing a large picture of the flat view into `path`.
    fn start_export(&mut self, ctx: &egui::Context, dialog: export::Dialog, path: PathBuf) {
        let Some(doc) = &self.doc else { return };
        if doc.layout.only_3d() {
            let what = match &doc.layout {
                l if l.stacked() => "stacked tensors have",
                l if l.coil.is_some() => "a helix has",
                l if l.sphere.is_some() => "a sphere has",
                l if l.plant.is_some() => "a plant has",
                _ => "a spiral in 3D has",
            };
            let mut message = format!("{what} no flat view to export");
            if let Some(shot) = &self.shot {
                eprintln!("error: {message}");
                shot.done.store(true, Ordering::Relaxed);
            }
            message[..1].make_ascii_uppercase();
            *self.export_result.lock().unwrap() = Some(message);
            return;
        }
        let area = self.export_area(doc, &dialog);
        let plan = export::Plan::new(
            doc,
            &self.settings.mapping,
            self.settings.view.background,
            self.highlight,
            area,
            dialog.width,
            dialog.transparent,
        );
        *self.export_result.lock().unwrap() = None;
        let ctx = ctx.clone();
        self.export_job = Some(export::Job::start(doc.store.clone(), plan, path, move || ctx.request_repaint()));
    }

    /// Passes on the news of the large picture being drawn, and shows the window that asks for one.
    fn export_ui(&mut self, ctx: &egui::Context) {
        if let Some(job) = &self.export_job {
            if let Some(message) = job.finished() {
                if let Some(shot) = &self.shot {
                    eprintln!("{message}");
                    shot.done.store(true, Ordering::Relaxed);
                }
                *self.export_result.lock().unwrap() = Some(message);
                self.export_job = None;
            } else {
                ctx.request_repaint_after(std::time::Duration::from_millis(200));
            }
        }
        let (Some(mut dialog), Some(doc)) = (self.export_dialog, &self.doc) else {
            self.export_dialog = None;
            return;
        };
        let area = self.export_area(doc, &dialog);
        let (mut open, mut go) = (true, false);
        egui::Window::new("Export a large PNG").open(&mut open).resizable(false).collapsible(false).show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label("Area");
                ui.selectable_value(&mut dialog.whole, false, "What the window shows");
                ui.selectable_value(&mut dialog.whole, true, "The whole picture");
            });
            ui.horizontal(|ui| {
                ui.label("Width");
                let range = export::MIN_WIDTH..=export::MAX_WIDTH;
                ui.add(egui::DragValue::new(&mut dialog.width).range(range).speed(50.0).suffix(" px"));
                for (label, width) in [("4K", 4000), ("8K", 8000), ("12K", 12_000), ("16K", 16_000), ("24K", 24_000)] {
                    if ui.small_button(label).clicked() {
                        dialog.width = width;
                    }
                }
            });
            ui.checkbox(&mut dialog.transparent, "Transparent background")
                .on_hover_text("Leaves the paper bare around the weights instead of printing the background.");
            let (w, h) = (dialog.width, export::height_for(&area, dialog.width));
            let pixels = w as u64 * h as u64;
            let cm = |px: u32| px as f64 / export::DPI * 2.54;
            ui.add_space(4.0);
            ui.label(format!("{w} × {h} pixels  ·  {:.0} megapixels", pixels as f64 / 1e6));
            ui.label(format!(
                "{:.0} × {:.0} cm  ({:.1} × {:.1} in) at {:.0} dpi",
                cm(w),
                cm(h),
                w as f64 / export::DPI,
                h as f64 / export::DPI,
                export::DPI
            ));
            let per_weight = w as f64 / area.w;
            ui.weak(if per_weight >= 1.0 {
                format!("{per_weight:.1} pixels per weight")
            } else {
                format!("{:.0} weights per pixel", 1.0 / (per_weight * per_weight))
            });
            ui.weak("Only the weights are drawn: no names, outlines or written values.");
            ui.add_space(4.0);
            let too_large = pixels > export::MAX_PIXELS;
            if too_large {
                ui.colored_label(egui::Color32::from_rgb(255, 120, 110), "Too large: at most 4000 megapixels.");
            }
            let busy = self.export_job.is_some();
            let button = ui.add_enabled(!too_large && !busy && h > 0, egui::Button::new("Export…"));
            go = button.on_disabled_hover_text(if busy { "A picture is being exported." } else { "" }).clicked();
        });
        self.export_dialog = open.then_some(dialog);
        if go
            && let Some(path) =
                rfd::FileDialog::new().add_filter("PNG image", &["png"]).set_file_name("weights-large.png").save_file()
        {
            self.export_dialog = None;
            self.start_export(ctx, dialog, path);
        }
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
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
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
            self.runner.apply(doc, &mut self.settings.mapping, &ctx);
            // A video is made from finished pictures; it does its own fading.
            self.canvas.fade = if self.video.is_some() { None } else { self.runner.fade() };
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
        // A highlight belongs to the selected tensor.
        if self.highlight.is_some_and(|h| Some(h.tensor) != self.selected) {
            self.highlight = None;
        }
        self.canvas.highlight = self.highlight;
        if self.export_requested {
            self.export_requested = false;
            self.export_view(&ctx);
        }
        self.export_ui(&ctx);

        let menu = egui::Panel::top("menu").show(ui, |ui| self.menu(ui)).response.rect;
        let status = egui::Panel::bottom("status").show(ui, |ui| self.status(ui)).response.rect;
        self.video_area = egui::Rect::from_min_max(menu.left_bottom(), status.right_top());
        if self.doc.is_some() {
            egui::Panel::left("tensors").default_size(290.0).show(ui, |ui| self.tensor_list(ui));
            egui::Panel::right("inspector").default_size(310.0).show(ui, |ui| self.inspector(ui));
            if !self.settings.hide_run_panel
                && let Some(doc) = &self.doc
            {
                let mut out = self.runner.visible(&ctx);
                let strip = egui::Panel::bottom("run-strip").resizable(false);
                let panel = egui::Panel::bottom("run").resizable(false);
                let runner = &mut self.runner;
                egui::Panel::show_switched(ui, &mut out, strip, panel, |ui, expanded| {
                    if expanded { runner.ui(ui, doc) } else { runner.handle(ui) }
                });
            }
        }
        if let Some(doc) = &mut self.doc
            && doc.arrangement != self.settings.view.arrangement
        {
            doc.rearrange(self.settings.view.arrangement);
            let fit = self.canvas.fit_tensor.take();
            self.canvas.clear();
            self.scene.clear();
            self.canvas.fit_tensor = fit;
        }
        if let (Some(doc), Some(name)) = (&self.doc, self.options.explain.take()) {
            let group = doc.layout.groups.iter().position(|g| g.label == name).map(canvas::Explained::Group);
            let tensor = || doc.model.tensors.iter().position(|t| t.name.contains(name.as_str()));
            self.canvas.explained = group.or_else(|| tensor().map(|t| canvas::Explained::Tensor(t as u32)));
        }
        egui::CentralPanel::no_frame().show(ui, |ui| match &self.doc {
            Some(doc) if self.settings.view.three_d() => self.scene.show(
                ui,
                frame.wgpu_render_state(),
                &mut self.canvas,
                doc,
                &self.settings.mapping,
                self.mapping_gen,
                &self.settings.view,
                &mut self.selected,
            ),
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

        if let Some(name) = self.options.analysis.take() {
            match insight::Tab::named(&name) {
                Some(tab) => {
                    self.analysis.tab = tab;
                    self.analysis.open = true;
                    self.analysis.eager = true;
                    if let Some(find) = self.options.find.take() {
                        self.analysis.query = find;
                    }
                    if let Some(neuron) = self.options.neuron.take() {
                        self.analysis.trace = neuron;
                    }
                }
                None => eprintln!("--analysis: no tab is called {name}"),
            }
        }
        if let Some(doc) = &self.doc {
            self.analysis.show(&ctx, doc, &self.runner, self.selected);
        }

        self.record(&ctx);
        self.scripted_shot(&ctx);
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        if self.shot.is_none() && !self.quit_after_video {
            self.settings.run_speed = Some(self.runner.speed);
            self.settings.run_crossfade = Some(self.runner.crossfade);
            self.settings.run_panel_pinned = Some(self.runner.pinned);
            eframe::set_value(storage, SETTINGS_KEY, &self.settings);
        }
    }
}
