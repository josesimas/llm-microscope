//! The Analysis window: charts that are worked out on request, one per tab.

use super::Doc;
use super::run::{Runner, visible};
use egui::{Color32, FontId, Rect, Sense, Stroke, StrokeKind, TextureHandle, pos2, vec2};
use llm_microscope::analysis as compute;
use llm_microscope::explain::short_name;
use llm_microscope::infer::{Engine, LensCell, Step};
use llm_microscope::layout::block_of;
use llm_microscope::mapping::{Colormap, lut};
use llm_microscope::pyramid::stats::sample_stats;
use llm_microscope::pyramid::{Reference, Scale, View, ViewMode};
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Tab {
    Lens,
    Profile,
    Trace,
    Structure,
    Spectrum,
    Map,
}

impl Tab {
    const ALL: [Tab; 6] = [Tab::Lens, Tab::Profile, Tab::Trace, Tab::Structure, Tab::Spectrum, Tab::Map];

    fn label(self) -> &'static str {
        match self {
            Tab::Lens => "Logit lens",
            Tab::Profile => "Depth profile",
            Tab::Trace => "Neuron trace",
            Tab::Structure => "Rows and columns",
            Tab::Spectrum => "Singular values",
            Tab::Map => "Embedding map",
        }
    }

    /// The tab whose name contains `name`, spaces and capitals aside.
    pub fn named(name: &str) -> Option<Tab> {
        let plain = |s: &str| s.to_lowercase().replace(' ', "");
        Tab::ALL.into_iter().find(|t| plain(t.label()).contains(&plain(name)))
    }
}

type Slot<T> = Arc<Mutex<Option<Result<T, String>>>>;

/// Something worked out on another thread, for one key at a time.
struct Job<K, T> {
    key: Option<K>,
    slot: Slot<T>,
    done: Option<Result<T, String>>,
    started: Instant,
}

enum Poll<'a, T> {
    Idle,
    Running(f32),
    Ready(&'a T),
    Failed(&'a str),
}

impl<K: PartialEq, T: Send + 'static> Job<K, T> {
    fn new() -> Self {
        Self { key: None, slot: Arc::default(), done: None, started: Instant::now() }
    }

    fn start(&mut self, key: K, ctx: &egui::Context, work: impl FnOnce() -> anyhow::Result<T> + Send + 'static) {
        // A new slot: a thread still at work on an earlier key writes where nobody looks.
        *self = Self { key: Some(key), slot: Arc::default(), done: None, started: Instant::now() };
        let (slot, ctx) = (self.slot.clone(), ctx.clone());
        std::thread::spawn(move || {
            let result = work().map_err(|e| format!("{e:#}"));
            *slot.lock().unwrap() = Some(result);
            ctx.request_repaint();
        });
    }

    fn idle(&self, key: &K) -> bool {
        self.key.as_ref() != Some(key)
    }

    fn poll(&mut self, key: &K) -> Poll<'_, T> {
        if self.idle(key) {
            return Poll::Idle;
        }
        if self.done.is_none() {
            self.done = self.slot.lock().unwrap().take();
        }
        match &self.done {
            None => Poll::Running(self.started.elapsed().as_secs_f32()),
            Some(Ok(value)) => Poll::Ready(value),
            Some(Err(e)) => Poll::Failed(e),
        }
    }

    fn busy(&self) -> bool {
        self.key.is_some() && self.done.is_none()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Metric {
    Rms,
    Outlier,
    Update,
    Diff,
}

pub struct Analysis {
    pub open: bool,
    pub tab: Tab,
    /// Start the slow tabs without waiting for their button, for scripted pictures.
    pub eager: bool,
    lens: Job<(usize, usize), Vec<Vec<LensCell>>>,
    metric: Metric,
    diff: Job<usize, Vec<Option<f32>>>,
    /// Block and number of the neuron that is traced.
    pub trace: (usize, usize),
    structure: Job<u32, compute::Structure>,
    sorted: bool,
    structure_picture: Option<(u32, bool, TextureHandle)>,
    spectrum: Job<u32, compute::Spectrum>,
    map: Job<u32, compute::RowMap>,
    map_picture: Option<(u32, TextureHandle, [f32; 4])>,
    pub query: String,
    near: Job<(u32, u64), Vec<(u64, f32)>>,
    /// The engine of the model, for token texts, with the model it belongs to.
    engine: Option<(usize, Option<Arc<Engine>>)>,
}

impl Default for Analysis {
    fn default() -> Self {
        Self {
            open: false,
            tab: Tab::Lens,
            eager: false,
            lens: Job::new(),
            metric: Metric::Rms,
            diff: Job::new(),
            trace: (0, 0),
            structure: Job::new(),
            sorted: false,
            structure_picture: None,
            spectrum: Job::new(),
            map: Job::new(),
            map_picture: None,
            query: String::new(),
            near: Job::new(),
            engine: None,
        }
    }
}

const SERIES: [Color32; 10] = [
    Color32::from_rgb(86, 156, 214),
    Color32::from_rgb(244, 135, 46),
    Color32::from_rgb(92, 196, 110),
    Color32::from_rgb(226, 92, 96),
    Color32::from_rgb(170, 130, 220),
    Color32::from_rgb(196, 150, 110),
    Color32::from_rgb(236, 140, 200),
    Color32::from_rgb(160, 160, 160),
    Color32::from_rgb(210, 200, 70),
    Color32::from_rgb(70, 200, 210),
];

const PANEL: Color32 = Color32::from_rgb(22, 24, 28);

struct Series {
    name: String,
    values: Vec<Option<f32>>,
}

fn number(v: f32) -> String {
    if v == 0.0 {
        "0".into()
    } else if v.abs() >= 1000.0 || v.abs() < 0.001 {
        format!("{v:.2e}")
    } else {
        format!("{v:.4}")
    }
}

/// A line chart with a legend. Pointing at it lists the values at that place.
fn line_chart(ui: &mut egui::Ui, height: f32, series: &[Series], log: bool, at: impl Fn(usize) -> String) {
    let scale = |v: f32| if log { v.max(1e-30).ln() } else { v };
    let shown = |v: &Option<f32>| v.filter(|v| v.is_finite() && (!log || *v > 0.0));
    let (lo, hi) = series
        .iter()
        .flat_map(|s| s.values.iter().filter_map(shown))
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), v| (lo.min(v), hi.max(v)));
    let n = series.iter().map(|s| s.values.len()).max().unwrap_or(0);
    let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 3.0, PANEL);
    let small = FontId::proportional(10.5);
    if n == 0 || lo > hi {
        painter.text(rect.center(), egui::Align2::CENTER_CENTER, "Nothing to plot", small, Color32::GRAY);
        return;
    }
    let lo = if log { lo } else { lo.min(0.0) };
    let (slo, shi) = (scale(lo), scale(hi));
    let span = if shi > slo { shi - slo } else { 1.0 };
    let plot = Rect::from_min_max(rect.min + vec2(58.0, 10.0), rect.max - vec2(10.0, 20.0));
    let x = |i: usize| plot.left() + plot.width() * if n > 1 { i as f32 / (n - 1) as f32 } else { 0.5 };
    let y = |v: f32| plot.bottom() - plot.height() * (scale(v) - slo) / span;
    let grey = Color32::from_gray(150);
    for k in 0..=4 {
        let s = slo + span * k as f32 / 4.0;
        let v = if log { s.exp() } else { s };
        let py = plot.bottom() - plot.height() * k as f32 / 4.0;
        painter.line_segment([pos2(plot.left(), py), pos2(plot.right(), py)], Stroke::new(1.0, Color32::from_gray(44)));
        painter.text(pos2(plot.left() - 5.0, py), egui::Align2::RIGHT_CENTER, number(v), small.clone(), grey);
    }
    painter.text(pos2(plot.left(), plot.bottom() + 4.0), egui::Align2::LEFT_TOP, at(0), small.clone(), grey);
    painter.text(pos2(plot.right(), plot.bottom() + 4.0), egui::Align2::RIGHT_TOP, at(n - 1), small.clone(), grey);
    for (k, s) in series.iter().enumerate() {
        let colour = SERIES[k % SERIES.len()];
        // Runs of points, broken where a value is missing.
        let mut runs: Vec<Vec<egui::Pos2>> = vec![Vec::new()];
        for (i, v) in s.values.iter().enumerate() {
            match shown(v) {
                Some(v) => runs.last_mut().unwrap().push(pos2(x(i), y(v))),
                None => runs.push(Vec::new()),
            }
        }
        for run in runs {
            if run.len() == 1 {
                painter.circle_filled(run[0], 2.0, colour);
            } else if run.len() > 1 {
                painter.add(egui::Shape::line(run, Stroke::new(1.5, colour)));
            }
        }
    }
    if let Some(p) = response.hover_pos().filter(|p| plot.expand(4.0).contains(*p)) {
        let share = (p.x - plot.left()) / plot.width().max(1.0);
        let i = (share * (n.max(2) - 1) as f32).round().clamp(0.0, (n - 1) as f32) as usize;
        let mark = Stroke::new(1.0, Color32::from_gray(110));
        painter.line_segment([pos2(x(i), plot.top()), pos2(x(i), plot.bottom())], mark);
        let mut text = at(i);
        for s in series {
            if let Some(v) = s.values.get(i).copied().flatten() {
                text += &format!("\n{}  {}", s.name, number(v));
            }
        }
        response.on_hover_text_at_pointer(text);
    }
    if series.len() > 1 {
        ui.horizontal_wrapped(|ui| {
            for (k, s) in series.iter().enumerate() {
                let colour = SERIES[k % SERIES.len()];
                let (swatch, _) = ui.allocate_exact_size(vec2(10.0, 10.0), Sense::hover());
                ui.painter().rect_filled(swatch, 2.0, colour);
                ui.colored_label(colour, &s.name);
                ui.add_space(6.0);
            }
        });
    }
}

fn waiting(ui: &mut egui::Ui, what: &str, seconds: f32) {
    ui.horizontal(|ui| {
        ui.spinner();
        ui.label(format!("{what}… {seconds:.0} s"));
    });
}

fn failed(ui: &mut egui::Ui, why: &str) {
    ui.colored_label(Color32::from_rgb(255, 120, 110), why);
}

/// Dark text on light fills and the reverse.
fn ink(fill: [u8; 3]) -> Color32 {
    let light = 0.299 * fill[0] as f32 + 0.587 * fill[1] as f32 + 0.114 * fill[2] as f32;
    if light > 140.0 { Color32::BLACK } else { Color32::from_gray(235) }
}

fn shade(table: &[[u8; 3]; 256], share: f32) -> Color32 {
    let c = table[(share.clamp(0.0, 1.0) * 255.0) as usize];
    Color32::from_rgb(c[0], c[1], c[2])
}

/// What the feed-forward neurons of the block whose down matrix is `down` did for a token.
fn fired(step: &Step, down: u32) -> Option<Arc<[f32]>> {
    step.inputs.iter().find(|(t, _)| *t == down).and_then(|(_, s)| match s {
        Scale::Cols(x) => Some(x.clone()),
        Scale::Row(_) => None,
    })
}

impl Analysis {
    /// Forgets everything worked out for the model that was open.
    pub fn reset(&mut self) {
        *self = Self { open: self.open, tab: self.tab, eager: self.eager, metric: self.metric, ..Self::default() };
    }

    /// Whether something is still being worked out.
    pub fn busy(&self) -> bool {
        self.open
            && (self.lens.busy()
                || self.diff.busy()
                || self.structure.busy()
                || self.spectrum.busy()
                || self.map.busy()
                || self.near.busy())
    }

    /// Opens the neuron trace on one neuron.
    pub fn trace_neuron(&mut self, block: usize, neuron: usize) {
        self.trace = (block, neuron);
        self.tab = Tab::Trace;
        self.open = true;
    }

    /// The engine of the model: the one of the run panel, or one made here for token texts.
    fn engine(&mut self, doc: &Doc, runner: &Runner) -> Option<Arc<Engine>> {
        if let Some(engine) = runner.engine() {
            return Some(engine);
        }
        let id = Arc::as_ptr(&doc.model) as usize;
        if self.engine.as_ref().is_none_or(|(of, _)| *of != id) {
            self.engine = Some((id, Engine::new(doc.model.clone()).ok().map(Arc::new)));
        }
        self.engine.as_ref().and_then(|(_, e)| e.clone())
    }

    pub fn show(&mut self, ctx: &egui::Context, doc: &Doc, runner: &Runner, selected: Option<u32>) {
        if !self.open {
            return;
        }
        let mut open = true;
        egui::Window::new("Analysis").open(&mut open).default_size([780.0, 560.0]).min_width(420.0).show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                for tab in Tab::ALL {
                    ui.selectable_value(&mut self.tab, tab, tab.label());
                }
            });
            ui.separator();
            egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| match self.tab {
                Tab::Lens => self.lens_tab(ui, runner),
                Tab::Profile => self.profile_tab(ui, doc, runner),
                Tab::Trace => self.trace_tab(ui, doc, runner),
                Tab::Structure => self.structure_tab(ui, doc, selected),
                Tab::Spectrum => self.spectrum_tab(ui, doc, selected),
                Tab::Map => self.map_tab(ui, doc, runner),
            });
        });
        self.open = open;
    }

    // ---- logit lens --------------------------------------------------------------------------

    fn lens_tab(&mut self, ui: &mut egui::Ui, runner: &Runner) {
        ui.weak(
            "What the model would say next if it stopped after each block. A column is a token of the text, a row a \
             block; each cell names the most likely next token at that point, and its colour is the probability, at \
             that point, of the token the model predicts in the end.",
        );
        let (Some((steps, texts, done)), Some(engine)) = (runner.snapshot(), runner.engine()) else {
            ui.label("Run a prompt in the Run panel first.");
            return;
        };
        if !done {
            ui.label("The lens is worked out when the run has finished.");
            return;
        }
        let key = (Arc::as_ptr(&steps[0]) as usize, steps.len());
        if self.lens.idle(&key) {
            let (steps, engine) = (steps.clone(), engine.clone());
            self.lens.start(key, ui.ctx(), move || {
                let layers = engine.cfg.layers;
                let (mut residuals, mut targets) = (Vec::new(), Vec::new());
                for s in &steps {
                    residuals.extend_from_slice(&s.residual);
                    targets.extend(std::iter::repeat_n(s.top.first().map_or(0, |t| t.0), layers));
                }
                let cells = engine.lens(&residuals, &targets)?;
                Ok(cells.chunks(layers.max(1)).map(<[LensCell]>::to_vec).collect())
            });
        }
        let cells = match self.lens.poll(&key) {
            Poll::Ready(cells) => cells,
            Poll::Running(t) => return waiting(ui, "Reading the output matrix for every block of every token", t),
            Poll::Failed(e) => return failed(ui, e),
            Poll::Idle => return,
        };
        let layers = cells.first().map_or(0, Vec::len);
        let count = cells.len();
        if layers == 0 {
            return;
        }
        let text = |t: u32| visible(&engine.tokenizer.token_text(t));
        let token = |t: usize| texts.get(t).map_or("", String::as_str);
        let table = lut(Colormap::Inferno);
        let (left, top, ch) = (50.0, 20.0, 15.0);
        let cw = ((ui.available_width() - left - 16.0) / count.max(1) as f32).clamp(54.0, 120.0);
        let chosen = runner.showing();
        egui::ScrollArea::horizontal().auto_shrink(false).show(ui, |ui| {
            let size = vec2(left + cw * count as f32, top + ch * layers as f32 + 22.0);
            let (rect, response) = ui.allocate_exact_size(size, Sense::hover());
            let painter = ui.painter_at(rect);
            let font = FontId::monospace(10.5);
            let cell = |t: usize, l: usize| {
                Rect::from_min_size(rect.min + vec2(left + cw * t as f32, top + ch * l as f32), vec2(cw, ch))
            };
            let write = |frame: Rect, text: String, colour: Color32| {
                painter.with_clip_rect(frame.shrink2(vec2(2.0, 0.0))).text(
                    frame.left_center() + vec2(3.0, 0.0),
                    egui::Align2::LEFT_CENTER,
                    text,
                    font.clone(),
                    colour,
                );
            };
            for l in 0..layers {
                let at = pos2(rect.left() + left - 6.0, cell(0, l).center().y);
                painter.text(at, egui::Align2::RIGHT_CENTER, format!("blk.{l}"), font.clone(), Color32::from_gray(150));
            }
            for (t, column) in cells.iter().enumerate() {
                let head = Rect::from_min_size(rect.min + vec2(left + cw * t as f32, 0.0), vec2(cw, top));
                let colour = if chosen == Some(t) { Color32::WHITE } else { Color32::from_gray(170) };
                write(head, token(t).to_string(), colour);
                for (l, c) in column.iter().enumerate() {
                    let r = cell(t, l);
                    // Square root, so that small probabilities are told apart.
                    let fill = table[(c.p_target.clamp(0.0, 1.0).sqrt() * 255.0) as usize];
                    painter.rect_filled(r.shrink(0.5), 0.0, Color32::from_rgb(fill[0], fill[1], fill[2]));
                    write(r, text(c.top), ink(fill));
                }
                // Under each column, what the model predicts in the end.
                let foot = Rect::from_min_size(cell(t, layers).min + vec2(0.0, 3.0), vec2(cw, 16.0));
                if let Some(last) = column.last() {
                    write(foot, format!("→{}", text(last.top)), Color32::from_rgb(255, 176, 46));
                }
            }
            if let Some(p) = response.hover_pos() {
                let t = ((p.x - rect.left() - left) / cw).floor();
                let l = ((p.y - rect.top() - top) / ch).floor();
                if t >= 0.0 && l >= 0.0 && (t as usize) < count && (l as usize) < layers {
                    let (t, l) = (t as usize, l as usize);
                    let (c, last) = (cells[t][l], cells[t][layers - 1]);
                    painter.rect_stroke(cell(t, l), 0.0, Stroke::new(1.5, Color32::WHITE), StrokeKind::Inside);
                    response.on_hover_text_at_pointer(format!(
                        "After blk.{l}, at \"{}\":\nmost likely next  \"{}\"  {:.1} %\nthe final answer  \"{}\"  {:.1} %",
                        token(t),
                        text(c.top),
                        c.p_top * 100.0,
                        text(last.top),
                        c.p_target * 100.0
                    ));
                }
            }
        });
    }

    // ---- depth profile -----------------------------------------------------------------------

    fn profile_tab(&mut self, ui: &mut egui::Ui, doc: &Doc, runner: &Runner) {
        ui.weak("One figure per block, from the first block on the left to the last on the right.");
        let comparing = doc.store.reference().is_some();
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(&mut self.metric, Metric::Rms, "Weight size")
                .on_hover_text("The root mean square of the weights of each matrix.");
            ui.selectable_value(&mut self.metric, Metric::Outlier, "Outliers")
                .on_hover_text("The largest weight of each matrix as a multiple of its root mean square.");
            ui.selectable_value(&mut self.metric, Metric::Update, "Change per block").on_hover_text(
                "For the token selected in the Run panel: how large what attention and the feed-forward network \
                 added to the token's vector was, relative to the vector.",
            );
            if comparing {
                ui.selectable_value(&mut self.metric, Metric::Diff, "Difference")
                    .on_hover_text("How much each matrix differs from the model compared with, relative to its size.");
            }
        });
        if self.metric == Metric::Diff && !comparing {
            self.metric = Metric::Rms;
        }
        if self.metric == Metric::Update {
            let step = runner.snapshot().zip(runner.showing()).and_then(|((steps, _, _), i)| steps.get(i).cloned());
            let Some(step) = step else {
                ui.label("Run a prompt in the Run panel first.");
                return;
            };
            let part = |k: usize| step.updates.iter().map(|u| Some(u[k])).collect();
            let series = [
                Series { name: "attention".into(), values: part(0) },
                Series { name: "feed-forward".into(), values: part(1) },
            ];
            line_chart(ui, 300.0, &series, false, |i| format!("blk.{i}"));
            return;
        }
        // The difference needs a look at every pair of tensors.
        let mut diffs: Option<Vec<Option<f32>>> = None;
        if self.metric == Metric::Diff {
            let Some(reference) = doc.store.reference() else { return };
            let key = Arc::as_ptr(&reference.model) as usize;
            if self.diff.idle(&key) {
                let (model, other) = (doc.model.clone(), reference.model.clone());
                self.diff.start(key, ui.ctx(), move || {
                    use rayon::prelude::*;
                    let reference = Reference::new(&model, other);
                    Ok((0..model.tensors.len() as u32)
                        .into_par_iter()
                        .map(|t| {
                            let view = View { tensor: t, mode: ViewMode::Diff, wrap: 0 };
                            let s = sample_stats(&model, Some(&reference), view).ok()?;
                            Some((s.mean * s.mean + s.std * s.std).sqrt())
                        })
                        .collect())
                });
            }
            match self.diff.poll(&key) {
                Poll::Ready(d) => diffs = Some(d.clone()),
                Poll::Running(t) => return waiting(ui, "Comparing a sample of every tensor", t),
                Poll::Failed(e) => return failed(ui, e),
                Poll::Idle => return,
            }
        }
        let mut series: Vec<Series> = Vec::new();
        let (mut unsampled, mut sampled) = (0, false);
        for (t, meta) in doc.model.tensors.iter().enumerate() {
            let Some((_, block)) = block_of(&meta.name) else { continue };
            if meta.shape.len() < 2 || !meta.drawable() {
                continue;
            }
            let Some(stats) = doc.store.stats(View { tensor: t as u32, mode: ViewMode::Scalar, wrap: 0 }) else {
                unsampled += 1;
                continue;
            };
            sampled |= !stats.exact;
            let rms = (stats.mean * stats.mean + stats.std * stats.std).sqrt();
            let value = match self.metric {
                Metric::Rms => Some(rms),
                Metric::Outlier => (rms > 0.0).then(|| stats.max.abs().max(stats.min.abs()) / rms),
                _ => diffs.as_ref().and_then(|d| d[t]).filter(|_| rms > 0.0).map(|d| d / rms),
            };
            let name = short_name(&meta.name);
            let at = series.iter().position(|s| s.name == name).unwrap_or_else(|| {
                series.push(Series { name: name.to_string(), values: Vec::new() });
                series.len() - 1
            });
            let values = &mut series[at].values;
            if values.len() <= block as usize {
                values.resize(block as usize + 1, None);
            }
            values[block as usize] = value;
        }
        if unsampled > 0 {
            ui.weak(format!("{unsampled} tensors have not been read yet."));
        }
        line_chart(ui, 320.0, &series, self.metric == Metric::Outlier, |i| format!("blk.{i}"));
        if sampled || self.metric == Metric::Diff {
            ui.weak("Some figures are from a sample of the tensor, which may miss its largest weight.");
        }
    }

    // ---- neuron trace ------------------------------------------------------------------------

    fn trace_tab(&mut self, ui: &mut egui::Ui, doc: &Doc, runner: &Runner) {
        ui.weak(
            "One neuron of a block's feed-forward network: how strongly it fired for each token of the text. \
             Press N with the pointer over a weight of ffn_down, ffn_up or ffn_gate to pick that weight's neuron.",
        );
        let (Some((steps, texts, _)), Some(engine)) = (runner.snapshot(), runner.engine()) else {
            ui.label("Run a prompt in the Run panel first.");
            return;
        };
        let layers = engine.cfg.layers.max(1);
        self.trace.0 = self.trace.0.min(layers - 1);
        let width_of = |block: usize| {
            engine.ffn_down(block).map_or(1, |down| (doc.model.tensors[down as usize].cols as usize).max(1))
        };
        let chosen = runner.showing();
        ui.horizontal(|ui| {
            ui.label("Block");
            ui.add(egui::DragValue::new(&mut self.trace.0).range(0..=layers - 1));
            let neurons = width_of(self.trace.0);
            self.trace.1 = self.trace.1.min(neurons - 1);
            ui.label("Neuron");
            ui.add(egui::DragValue::new(&mut self.trace.1).range(0..=neurons - 1));
            let strongest = ui
                .button("Strongest for the selected token")
                .on_hover_text("The neuron of this block that fired most for the token selected in the Run panel.");
            let step = chosen.and_then(|i| steps.get(i));
            if strongest.clicked()
                && let Some(x) = step.zip(engine.ffn_down(self.trace.0)).and_then(|(s, down)| fired(s, down))
            {
                let best = x.iter().enumerate().max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()));
                self.trace.1 = best.map_or(0, |b| b.0);
            }
        });
        let (block, neuron) = self.trace;
        let Some(down) = engine.ffn_down(block) else { return };
        let values: Vec<f32> =
            steps.iter().map(|s| fired(s, down).and_then(|x| x.get(neuron).copied()).unwrap_or(0.0)).collect();
        let top = values.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-12);
        let negative = values.iter().any(|&v| v < 0.0);
        let bw = ((ui.available_width() - 12.0) / values.len().max(1) as f32).clamp(30.0, 80.0);
        egui::ScrollArea::horizontal().auto_shrink(false).show(ui, |ui| {
            let (rect, response) = ui.allocate_exact_size(vec2(bw * values.len() as f32, 210.0), Sense::hover());
            let painter = ui.painter_at(rect);
            painter.rect_filled(rect, 3.0, PANEL);
            let bars = Rect::from_min_max(rect.min + vec2(0.0, 8.0), rect.max - vec2(0.0, 22.0));
            let zero = if negative { bars.center().y } else { bars.bottom() };
            let reach = if negative { bars.height() / 2.0 } else { bars.height() };
            let axis = Stroke::new(1.0, Color32::from_gray(90));
            painter.line_segment([pos2(bars.left(), zero), pos2(bars.right(), zero)], axis);
            for (i, &v) in values.iter().enumerate() {
                let x0 = rect.left() + bw * i as f32;
                let bar = Rect::from_two_pos(pos2(x0 + 2.0, zero), pos2(x0 + bw - 2.0, zero - v / top * reach));
                let colour = if v >= 0.0 { Color32::from_rgb(226, 92, 96) } else { Color32::from_rgb(86, 156, 214) };
                painter.rect_filled(bar, 1.0, colour);
                let label = Rect::from_min_size(pos2(x0, bars.bottom() + 3.0), vec2(bw, 18.0));
                let colour = if chosen == Some(i) { Color32::WHITE } else { Color32::from_gray(165) };
                painter.with_clip_rect(label.shrink2(vec2(1.0, 0.0))).text(
                    label.center(),
                    egui::Align2::CENTER_CENTER,
                    texts.get(i).map_or("", String::as_str),
                    FontId::monospace(10.5),
                    colour,
                );
                if chosen == Some(i) {
                    let frame = Rect::from_min_max(pos2(x0, bars.top()), pos2(x0 + bw, rect.bottom()));
                    painter.rect_stroke(frame, 2.0, Stroke::new(1.0, Color32::from_gray(120)), StrokeKind::Inside);
                }
            }
            if let Some(p) = response.hover_pos() {
                let i = (((p.x - rect.left()) / bw) as usize).min(values.len().saturating_sub(1));
                if let Some(v) = values.get(i) {
                    let token = texts.get(i).map_or("", String::as_str);
                    response.on_hover_text_at_pointer(format!(
                        "\"{token}\"\nneuron {neuron} of blk.{block}: {}",
                        number(*v)
                    ));
                }
            }
        });
        ui.weak(format!("Largest: {}. Red bars are positive, blue negative.", number(top)));
    }

    // ---- rows and columns --------------------------------------------------------------------

    fn structure_tab(&mut self, ui: &mut egui::Ui, doc: &Doc, selected: Option<u32>) {
        ui.weak(
            "The selected tensor in small, with the strength (root mean square) of every column along the top and \
             of every row down the left. Sorted, the strongest rows and columns come first, which gathers what is \
             spread over the matrix into one corner.",
        );
        let Some(tensor) = selected.filter(|&t| (t as usize) < doc.model.tensors.len()) else {
            ui.label("Select a tensor first.");
            return;
        };
        let meta = &doc.model.tensors[tensor as usize];
        ui.horizontal(|ui| {
            ui.monospace(&meta.name);
            ui.checkbox(&mut self.sorted, "Sort rows and columns by strength");
        });
        if self.structure.idle(&tensor) {
            let model = doc.model.clone();
            self.structure.start(tensor, ui.ctx(), move || compute::structure(&model, tensor, 384));
        }
        let sorted = self.sorted;
        let s = match self.structure.poll(&tensor) {
            Poll::Ready(s) => s,
            Poll::Running(t) => return waiting(ui, "Reading the tensor", t),
            Poll::Failed(e) => return failed(ui, e),
            Poll::Idle => return,
        };
        const STRIP: usize = 12;
        const EDGE: usize = STRIP + 3;
        let current = self.structure_picture.as_ref().is_some_and(|(t, so, _)| (*t, *so) == (tensor, sorted));
        if !current {
            let (w, h) = (s.width, s.height);
            let (iw, ih) = (w + EDGE, h + EDGE);
            let mut pixels = vec![PANEL; iw * ih];
            let cells = if sorted { &s.sorted } else { &s.plain };
            // The brightest colour goes to a cell near the top, so that one cell cannot darken the rest.
            let mut order: Vec<f32> = cells.iter().copied().filter(|v| v.is_finite()).collect();
            order.sort_by(f32::total_cmp);
            let top = order.get(order.len().saturating_sub(1) * 995 / 1000).copied().unwrap_or(1.0).max(1e-30);
            let inferno = lut(Colormap::Inferno);
            for y in 0..h {
                for x in 0..w {
                    pixels[(y + EDGE) * iw + x + EDGE] = shade(inferno, cells[y * w + x] / top);
                }
            }
            // The strips: the strongest row or column that falls on each cell.
            let strip = |values: &[f32], cells: usize| -> Vec<f32> {
                let mut values = values.to_vec();
                if sorted {
                    values.sort_by(|a, b| b.total_cmp(a));
                }
                let mut out = vec![0f32; cells];
                for (i, v) in values.iter().enumerate() {
                    let at = i * cells / values.len().max(1);
                    out[at] = out[at].max(*v);
                }
                let top = out.iter().copied().fold(0f32, f32::max).max(1e-30);
                out.iter().map(|v| v / top).collect()
            };
            let viridis = lut(Colormap::Viridis);
            for (x, v) in strip(&s.col_rms, w).into_iter().enumerate() {
                for y in 0..STRIP {
                    pixels[y * iw + x + EDGE] = shade(viridis, v);
                }
            }
            for (y, v) in strip(&s.row_rms, h).into_iter().enumerate() {
                for x in 0..STRIP {
                    pixels[(y + EDGE) * iw + x] = shade(viridis, v);
                }
            }
            let image = egui::ColorImage::new([iw, ih], pixels);
            let texture = ui.ctx().load_texture("structure", image, egui::TextureOptions::NEAREST);
            self.structure_picture = Some((tensor, sorted, texture));
        }
        let Some((_, _, texture)) = &self.structure_picture else { return };
        let size = texture.resolution_vec2();
        let fit = ((ui.available_width() - 8.0) / size.x).min(520.0 / size.y).clamp(0.25, 6.0);
        let (rect, response) = ui.allocate_exact_size(size * fit, Sense::hover());
        ui.painter().image(texture.id(), rect, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
        if let Some(p) = response.hover_pos().filter(|_| !sorted) {
            let x = ((p.x - rect.left()) / fit) as usize;
            let y = ((p.y - rect.top()) / fit) as usize;
            if x >= EDGE && y >= EDGE && x - EDGE < s.width && y - EDGE < s.height {
                let (cx, cy) = (x - EDGE, y - EDGE);
                let col = cx * s.col_rms.len() / s.width;
                let row = cy * s.row_rms.len() / s.height;
                response.on_hover_text_at_pointer(format!(
                    "row {row}  (strength {})\ncolumn {col}  (strength {})\nhere {}",
                    number(s.row_rms[row]),
                    number(s.col_rms[col]),
                    number(s.plain[cy * s.width + cx])
                ));
            }
        }
        let spread = |v: &[f32]| {
            let (lo, hi) = v.iter().fold((f32::INFINITY, 0f32), |(lo, hi), &x| (lo.min(x), hi.max(x)));
            format!("{} … {}", number(lo), number(hi))
        };
        ui.weak(format!(
            "Rows: {} of strength {}.   Columns: {} of strength {}.",
            s.row_rms.len(),
            spread(&s.row_rms),
            s.col_rms.len(),
            spread(&s.col_rms)
        ));
    }

    // ---- singular values ---------------------------------------------------------------------

    fn spectrum_tab(&mut self, ui: &mut egui::Ui, doc: &Doc, selected: Option<u32>) {
        ui.weak(
            "The singular values of the selected tensor, largest first: how strongly the matrix acts along each of \
             its directions. A curve that falls away quickly means the matrix does most of its work in few \
             directions.",
        );
        let Some(tensor) = selected.filter(|&t| (t as usize) < doc.model.tensors.len()) else {
            ui.label("Select a tensor first.");
            return;
        };
        let meta = &doc.model.tensors[tensor as usize];
        ui.monospace(&meta.name);
        if self.spectrum.idle(&tensor) {
            let go = ui
                .button("Work out the singular values")
                .on_hover_text("A few seconds for a matrix of a few thousand rows and columns.")
                .clicked();
            if self.eager || go {
                let model = doc.model.clone();
                self.spectrum.start(tensor, ui.ctx(), move || compute::spectrum(&model, tensor));
            }
        }
        let s = match self.spectrum.poll(&tensor) {
            Poll::Ready(s) => s,
            Poll::Running(t) => return waiting(ui, "Working out the singular values", t),
            Poll::Failed(e) => return failed(ui, e),
            Poll::Idle => return,
        };
        let series = [Series { name: "singular value".into(), values: s.values.iter().map(|&v| Some(v)).collect() }];
        line_chart(ui, 300.0, &series, true, |i| format!("number {}", i + 1));
        let n = s.values.len();
        ui.label(format!(
            "{n} singular values, from {} down to {}.",
            number(s.values.first().copied().unwrap_or(0.0)),
            number(s.values.last().copied().unwrap_or(0.0))
        ));
        ui.label(format!(
            "Effective rank {:.0} of {n}. Half of the squared total is in the first {}, 90 % in {}, 99 % in {}.",
            s.effective_rank(),
            s.count_for(0.5),
            s.count_for(0.9),
            s.count_for(0.99)
        ));
        if let Some(rows) = s.sampled_rows {
            ui.weak(format!("From {rows} evenly spread rows of {}, scaled up to stand for all of them.", meta.rows));
        }
        ui.weak("The smallest values are only accurate to about a ten-thousandth of the largest.");
    }

    // ---- embedding map -----------------------------------------------------------------------

    fn map_tab(&mut self, ui: &mut egui::Ui, doc: &Doc, runner: &Runner) {
        ui.weak(
            "Every token of the vocabulary as a point: its row of the embedding table, seen along the two \
             directions in which the rows differ most. Tokens the model treats alike lie close together, as far as \
             two directions can show.",
        );
        let engine = self.engine(doc, runner);
        let known = ["token_embd", "embed_tokens", "wte", "tok_embeddings", "word_embeddings"];
        let by_name =
            || doc.model.tensors.iter().position(|t| known.iter().any(|k| t.name.contains(k)) && t.shape.len() == 2);
        let Some(tensor) = engine.as_ref().map(|e| e.embedding()).or_else(|| by_name().map(|t| t as u32)) else {
            ui.label("This model has no tensor that is recognised as the token embedding.");
            return;
        };
        let meta = &doc.model.tensors[tensor as usize];
        ui.monospace(&meta.name);
        if self.map.idle(&tensor) {
            let go = ui.button("Draw the map").on_hover_text("Reads the whole table twice; a few seconds.").clicked();
            if self.eager || go {
                let model = doc.model.clone();
                self.map.start(tensor, ui.ctx(), move || compute::row_map(&model, tensor));
            }
        }
        let map = match self.map.poll(&tensor) {
            Poll::Ready(map) => map,
            Poll::Running(t) => return waiting(ui, "Reading the embedding table", t),
            Poll::Failed(e) => return failed(ui, e),
            Poll::Idle => return,
        };
        const SIDE: usize = 512;
        if self.map_picture.as_ref().is_none_or(|(t, _, _)| *t != tensor) {
            let (mut lo, mut hi) = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
            for p in &map.points {
                for k in 0..2 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
            }
            let pad = [(hi[0] - lo[0]).max(1e-12) * 0.03, (hi[1] - lo[1]).max(1e-12) * 0.03];
            let bounds = [lo[0] - pad[0], lo[1] - pad[1], hi[0] + pad[0], hi[1] + pad[1]];
            let mut counts = vec![0u32; SIDE * SIDE];
            for p in &map.points {
                let x = ((p[0] - bounds[0]) / (bounds[2] - bounds[0]) * SIDE as f32) as usize;
                let y = ((p[1] - bounds[1]) / (bounds[3] - bounds[1]) * SIDE as f32) as usize;
                counts[y.min(SIDE - 1) * SIDE + x.min(SIDE - 1)] += 1;
            }
            let most = (counts.iter().copied().max().unwrap_or(1).max(1) as f32).ln_1p();
            let table = lut(Colormap::Viridis);
            let mut pixels = vec![Color32::from_rgb(16, 17, 20); SIDE * SIDE];
            for (pixel, &n) in pixels.iter_mut().zip(&counts) {
                if n > 0 {
                    *pixel = shade(table, 0.25 + 0.75 * (n as f32).ln_1p() / most);
                }
            }
            let image = egui::ColorImage::new([SIDE, SIDE], pixels);
            let texture = ui.ctx().load_texture("embedding-map", image, egui::TextureOptions::LINEAR);
            self.map_picture = Some((tensor, texture, bounds));
        }
        let Some((_, texture, bounds)) = &self.map_picture else { return };
        let bounds = *bounds;
        let text = |row: u64| match &engine {
            Some(e) => format!("\"{}\"", visible(&e.tokenizer.token_text(row as u32))),
            None => format!("row {row}"),
        };

        // The token asked about, and the tokens most like it.
        ui.horizontal(|ui| {
            ui.label("Find a token");
            ui.add(egui::TextEdit::singleline(&mut self.query).desired_width(140.0).hint_text("for example Paris"));
        });
        let asked: Option<u64> = if self.query.is_empty() {
            None
        } else if let Some(e) = &engine {
            // As a word in a sentence first, which most vocabularies store with a space before it.
            let spaced = e.tokenizer.encode(&format!(" {}", self.query));
            let bare = e.tokenizer.encode(&self.query);
            let token = if spaced.len() == 1 { spaced.first() } else { bare.first() };
            token.map(|&t| t as u64).filter(|&r| r < meta.rows)
        } else {
            self.query.trim().parse::<u64>().ok().filter(|&r| r < meta.rows)
        };
        let mut near: Vec<(u64, f32)> = Vec::new();
        if let Some(row) = asked {
            let key = (tensor, row);
            if self.near.idle(&key) {
                let model = doc.model.clone();
                self.near.start(key, ui.ctx(), move || compute::nearest_rows(&model, tensor, row, 12));
            }
            if let Poll::Ready(found) = self.near.poll(&key) {
                near = found.clone();
            }
        }

        ui.horizontal_top(|ui| {
            let side = (ui.available_width() - 250.0).clamp(200.0, 560.0);
            let (rect, response) = ui.allocate_exact_size(vec2(side, side), Sense::hover());
            let painter = ui.painter_at(rect);
            painter.image(texture.id(), rect, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
            let place = |p: [f32; 2]| {
                pos2(
                    rect.left() + (p[0] - bounds[0]) / (bounds[2] - bounds[0]) * rect.width(),
                    rect.top() + (p[1] - bounds[1]) / (bounds[3] - bounds[1]) * rect.height(),
                )
            };
            let mark = |row: u64, colour: Color32, big: bool| {
                let Some(&p) = map.points.get(row as usize) else { return };
                let (at, radius) = (place(p), if big { 4.5 } else { 3.0 });
                painter.circle_filled(at, radius, colour);
                painter.circle_stroke(at, radius, Stroke::new(1.0, Color32::BLACK));
                let galley = painter.layout_no_wrap(text(row), FontId::monospace(10.5), Color32::WHITE);
                let frame = Rect::from_min_size(at + vec2(6.0, -7.0), galley.size()).expand(2.0);
                painter.rect_filled(frame, 2.0, Color32::from_black_alpha(190));
                painter.galley(frame.min + vec2(2.0, 2.0), galley, Color32::WHITE);
            };
            for &(row, _) in near.iter().rev() {
                mark(row, Color32::from_rgb(120, 200, 255), false);
            }
            if let Some(row) = asked {
                mark(row, Color32::from_rgb(255, 176, 46), true);
            }
            if let Some(p) = response.hover_pos() {
                // The point nearest the pointer, if it is within a few pixels.
                let best = map
                    .points
                    .iter()
                    .enumerate()
                    .map(|(i, &q)| (i, place(q).distance_sq(p)))
                    .min_by(|a, b| a.1.total_cmp(&b.1));
                if let Some((row, _)) = best.filter(|b| b.1 < 64.0) {
                    painter.circle_stroke(place(map.points[row]), 4.0, Stroke::new(1.5, Color32::WHITE));
                    response.on_hover_text_at_pointer(format!("{}   (token {row})", text(row as u64)));
                }
            }
            ui.vertical(|ui| {
                ui.weak(format!(
                    "{} tokens. The two directions hold {:.1} % and {:.1} % of the differences between rows.",
                    map.points.len(),
                    map.explained[0] * 100.0,
                    map.explained[1] * 100.0
                ));
                if let Some(row) = asked {
                    ui.add_space(6.0);
                    ui.label(format!("{} is token {row}. Most alike, by the angle between their rows:", text(row)));
                    if near.is_empty() {
                        ui.spinner();
                    }
                    for (row, cosine) in &near {
                        ui.monospace(format!("{cosine:.3}  {}", text(*row)));
                    }
                }
            });
        });
    }
}
