//! The run panel: feeds a prompt through the model on a background thread and lets the user
//! pick a token to see what it did to the weights.

use super::Doc;
use egui::{Color32, RichText, Sense, Stroke, StrokeKind, vec2};
use llm_microscope::infer::{Engine, Session, Step};
use llm_microscope::mapping::{Display, Mapping};
use llm_microscope::pyramid::Activations;
use llm_microscope::source::Model;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Longest prompt accepted, in tokens. Every token keeps a few megabytes of activations.
const MAX_PROMPT_TOKENS: usize = 256;
pub const MAX_NEW_TOKENS: usize = 256;
/// Playback speed in tokens per second.
pub const DEFAULT_SPEED: f32 = 2.0;
const SPEEDS: std::ops::RangeInclusive<f32> = 0.1..=20.0;
/// How long an unpinned panel stays after the pointer has left it.
const LINGER: Duration = Duration::from_millis(600);

enum State {
    Loading,
    Running,
    Done,
    Failed(String),
}

struct Shared {
    steps: Vec<Arc<Step>>,
    /// Display text of each token.
    texts: Vec<String>,
    prompt_len: usize,
    state: State,
    seconds_per_token: f32,
}

struct Job {
    shared: Arc<Mutex<Shared>>,
    stop: Arc<AtomicBool>,
}

pub struct Runner {
    pub prompt: String,
    pub new_tokens: usize,
    /// Wrap the prompt as one user message in ChatML, for models trained on that format.
    pub chat: bool,
    engine: Arc<Mutex<Option<Arc<Engine>>>>,
    job: Option<Job>,
    selected: Option<usize>,
    /// Playing: the selection walks through the tokens, `speed` of them per second, and waits
    /// at the newest one while the model is still generating.
    follow: bool,
    /// Tokens per second while playing.
    pub speed: f32,
    /// When the selection last moved on by itself.
    advanced: Instant,
    /// Fade from one token's picture to the next instead of swapping them.
    pub crossfade: bool,
    /// Set when the user asks for a video of the walk through the tokens.
    pub want_video: bool,
    /// Bring the selected token into view in the list on the next frame.
    reveal: bool,
    /// Keep the panel open. Unpinned, it slides away when the pointer leaves it.
    pub pinned: bool,
    /// Draw arcs from the selected token to the tokens it looked at.
    pub arcs: bool,
    /// Whether the panel is out at the moment.
    shown: bool,
    /// Where the panel, or the strip that stands for it, was drawn.
    rect: egui::Rect,
    /// When the pointer left the panel.
    away: Option<Instant>,
    /// The prompt has the keyboard.
    editing: bool,
    /// A mouse button went down on the panel and is still held.
    grabbed: bool,
    /// The token whose activations the tile store currently holds.
    applied: Option<usize>,
    epoch: u32,
    /// Layer and head whose attention tints the tokens; `None` averages over all.
    layer: Option<usize>,
    head: Option<usize>,
}

impl Default for Runner {
    fn default() -> Self {
        Self {
            prompt: "The capital of France is".into(),
            new_tokens: 12,
            chat: false,
            engine: Arc::default(),
            job: None,
            selected: None,
            follow: true,
            speed: DEFAULT_SPEED,
            advanced: Instant::now(),
            crossfade: true,
            want_video: false,
            reveal: false,
            pinned: true,
            arcs: true,
            shown: false,
            rect: egui::Rect::NOTHING,
            away: None,
            editing: false,
            grabbed: false,
            applied: None,
            epoch: 0,
            layer: None,
            head: None,
        }
    }
}

/// A drawing-pin button: upright and lit when `pinned`, lying on its side when not.
fn pin_button(ui: &mut egui::Ui, pinned: bool) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(vec2(22.0, 20.0), Sense::click());
    let visuals = ui.style().interact_selectable(&response, pinned);
    let painter = ui.painter();
    if pinned || response.hovered() {
        painter.rect_filled(rect, 3.0, visuals.bg_fill);
    }
    let colour = if pinned { Color32::WHITE } else { Color32::from_gray(170) };
    // The pin is drawn pointing down, then turned 45 degrees when it is not holding anything.
    let (sin, cos) = if pinned { (0.0f32, 1.0f32) } else { (0.707, 0.707) };
    let at = |x: f32, y: f32| rect.center() + vec2(x * cos - y * sin, x * sin + y * cos);
    let line = Stroke::new(1.6, colour);
    // Cap, body, flange and needle.
    painter.line_segment([at(-3.0, -6.5), at(3.0, -6.5)], line);
    painter.add(egui::Shape::convex_polygon(
        vec![at(-2.0, -6.5), at(2.0, -6.5), at(2.0, -1.0), at(-2.0, -1.0)],
        colour,
        Stroke::NONE,
    ));
    painter.line_segment([at(-4.5, -0.5), at(4.5, -0.5)], line);
    painter.line_segment([at(0.0, -0.5), at(0.0, 7.0)], Stroke::new(1.2, colour));
    response.on_hover_text(if pinned {
        "Pinned: the panel stays open. Click to let it slide away when the pointer leaves it."
    } else {
        "Not pinned: the panel slides away when the pointer leaves it. Click to keep it open."
    })
}

/// Token text with its whitespace made visible.
/// Arcs from the chip of the selected token to the chips of the tokens it looked at most.
fn attention_arcs(painter: &egui::Painter, from: egui::Rect, chips: &[egui::Rect], looked: &[f32]) {
    const MOST: usize = 10;
    let mut to: Vec<(usize, f32)> = looked
        .iter()
        .copied()
        .enumerate()
        .filter(|&(i, w)| w >= 0.02 && chips.get(i).is_some_and(|c| *c != from))
        .collect();
    to.sort_by(|a, b| b.1.total_cmp(&a.1));
    to.truncate(MOST);
    // Faintest first, so that the strongest lies on top.
    for &(i, w) in to.iter().rev() {
        let chip = chips[i];
        let t = w.clamp(0.0, 1.0).sqrt();
        let stroke =
            Stroke::new(1.0 + 3.0 * t, Color32::from_rgba_unmultiplied(120, 200, 255, (90.0 + 165.0 * t) as u8));
        let same_line = (chip.center().y - from.center().y).abs() < 1.0;
        let (a, b) = if same_line {
            (from.center_top(), chip.center_top())
        } else if chip.center().y < from.center().y {
            (from.center_top(), chip.center_bottom())
        } else {
            (from.center_bottom(), chip.center_top())
        };
        // On one line the arc rises over the tokens between; across lines it leans sideways.
        let rise = if same_line { ((a.x - b.x).abs() * 0.25).clamp(6.0, 16.0) } else { 0.0 };
        let lean = if same_line { 0.0 } else { (a.x - b.x) * 0.25 };
        let (c1, c2) = (a + vec2(-lean, -rise), b + vec2(lean, -rise));
        painter.add(egui::epaint::CubicBezierShape::from_points_stroke(
            [a, c1, c2, b],
            false,
            Color32::TRANSPARENT,
            stroke,
        ));
        painter.circle_filled(b, 1.5 + 1.5 * t, stroke.color);
    }
}

pub(super) fn visible(text: &str) -> String {
    if text.is_empty() { "∅".into() } else { text.replace(' ', "·").replace('\n', "\\n").replace('\t', "\\t") }
}

impl Runner {
    /// Forgets everything about the model that was open.
    /// The tokens of the run so far with what the model did with each, and whether it has
    /// finished.
    pub fn snapshot(&self) -> Option<(Vec<Arc<Step>>, Vec<String>, bool)> {
        let s = self.job.as_ref()?.shared.lock().unwrap();
        let done = matches!(s.state, State::Done | State::Failed(_));
        (!s.steps.is_empty()).then(|| (s.steps.clone(), s.texts.clone(), done))
    }

    pub fn engine(&self) -> Option<Arc<Engine>> {
        self.engine.lock().unwrap().clone()
    }

    pub fn reset(&mut self) {
        self.stop();
        self.job = None;
        self.engine = Arc::default();
        self.selected = None;
        self.applied = None;
        self.follow = true;
        self.layer = None;
        self.head = None;
    }

    pub fn stop(&mut self) {
        if let Some(j) = &self.job {
            j.stop.store(true, Ordering::Relaxed);
        }
    }

    /// True while the model is still producing tokens.
    pub fn busy(&self) -> bool {
        self.job.as_ref().is_some_and(|j| matches!(j.shared.lock().unwrap().state, State::Loading | State::Running))
    }

    pub fn start(&mut self, model: Arc<Model>, ctx: &egui::Context) {
        self.stop();
        let shared = Arc::new(Mutex::new(Shared {
            steps: Vec::new(),
            texts: Vec::new(),
            prompt_len: 0,
            state: State::Loading,
            seconds_per_token: 0.0,
        }));
        let stop = Arc::new(AtomicBool::new(false));
        self.job = Some(Job { shared: shared.clone(), stop: stop.clone() });
        self.selected = None;
        self.applied = None;
        self.follow = true;

        let (slot, prompt, chat, new_tokens, ctx) =
            (self.engine.clone(), self.prompt.clone(), self.chat, self.new_tokens, ctx.clone());
        let work = move || -> anyhow::Result<()> {
            let cached = slot.lock().unwrap().clone();
            let engine = match cached {
                Some(e) => e,
                None => {
                    let e = Arc::new(Engine::new(model)?);
                    *slot.lock().unwrap() = Some(e.clone());
                    e
                }
            };
            let tok = &engine.tokenizer;
            let text = if chat && tok.has_special("<|im_start|>") {
                format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n")
            } else {
                prompt
            };
            let tokens = tok.encode(&text);
            if tokens.is_empty() {
                anyhow::bail!("the prompt is empty");
            }
            if tokens.len() > MAX_PROMPT_TOKENS {
                anyhow::bail!("the prompt has {} tokens; the limit is {MAX_PROMPT_TOKENS}", tokens.len());
            }
            {
                let mut s = shared.lock().unwrap();
                s.prompt_len = tokens.len();
                s.state = State::Running;
            }
            ctx.request_repaint();
            let mut session = Session::new(engine.clone());
            let mut steps = session.feed(&tokens)?;
            let mut generated = 0;
            loop {
                let next = steps.last().and_then(|s| s.top.first()).map(|t| t.0);
                {
                    let mut s = shared.lock().unwrap();
                    for step in steps {
                        s.texts.push(visible(&tok.token_text(step.token)));
                        s.steps.push(Arc::new(step));
                    }
                }
                ctx.request_repaint();
                let Some(next) = next else { break };
                if generated >= new_tokens || stop.load(Ordering::Relaxed) || Some(next) == tok.eos {
                    break;
                }
                let started = Instant::now();
                steps = session.feed(&[next])?;
                generated += 1;
                shared.lock().unwrap().seconds_per_token = started.elapsed().as_secs_f32();
            }
            Ok(())
        };
        let shared = self.job.as_ref().unwrap().shared.clone();
        std::thread::Builder::new()
            .name("inference".into())
            .spawn(move || {
                let result = work();
                let mut s = shared.lock().unwrap();
                s.state = match result {
                    Ok(()) => State::Done,
                    Err(e) => State::Failed(format!("{e:#}")),
                };
            })
            .expect("cannot start the inference thread");
    }

    /// True while the selection is still walking through the tokens by itself.
    pub fn playing(&self) -> bool {
        self.follow && self.job.is_some()
    }

    /// Seconds each token is shown for while playing.
    pub fn seconds_per_token(&self) -> f32 {
        1.0 / self.speed.clamp(*SPEEDS.start(), *SPEEDS.end())
    }

    /// Seconds a fade takes while playing: most of the time between two tokens. Zero when
    /// cross-fading is off.
    pub fn play_fade(&self) -> f32 {
        if self.crossfade { (self.seconds_per_token() * 0.7).min(1.5) } else { 0.0 }
    }

    /// How long the canvas should take to fade from one token's picture to the next.
    pub fn fade(&self) -> Option<Duration> {
        if !self.crossfade {
            return None;
        }
        // A short fade for single steps.
        Some(Duration::from_secs_f32(if self.playing() { self.play_fade() } else { 0.3 }))
    }

    /// Number of tokens that have been through the model.
    pub fn token_count(&self) -> usize {
        self.job.as_ref().map_or(0, |j| j.shared.lock().unwrap().steps.len())
    }

    /// The token whose picture the canvas has been given.
    pub fn showing(&self) -> Option<usize> {
        self.applied
    }

    /// Selects one token and stops playing.
    pub fn select(&mut self, token: usize) {
        self.selected = Some(token);
        self.follow = false;
        self.reveal = true;
    }

    /// Moves the selection by `delta` tokens.
    pub fn step_selection(&mut self, delta: i64) {
        let Some(job) = &self.job else { return };
        let n = job.shared.lock().unwrap().steps.len() as i64;
        if n == 0 {
            return;
        }
        let at = self.selected.map_or(n - 1, |s| s as i64);
        self.selected = Some((at + delta).clamp(0, n - 1) as usize);
        self.follow = false;
    }

    /// Hands the activations of the selected token to the tile store when the selection has
    /// changed, and switches the display to contributions the first time.
    pub fn apply(&mut self, doc: &Doc, mapping: &mut Mapping, ctx: &egui::Context) {
        let Some(job) = &self.job else { return };
        let step = {
            let s = job.shared.lock().unwrap();
            let n = s.steps.len();
            if n == 0 {
                return;
            }
            if self.selected.is_some_and(|i| i >= n) {
                self.selected = None;
            }
            if self.follow {
                let gap = Duration::from_secs_f32(1.0 / self.speed.clamp(*SPEEDS.start(), *SPEEDS.end()));
                let next = self.selected.map_or(0, |i| i + 1);
                let waited = self.advanced.elapsed();
                if next >= n {
                    // At the newest token: wait for the model, or stop when it has finished.
                    if matches!(s.state, State::Done | State::Failed(_)) {
                        self.follow = false;
                    }
                } else if self.selected.is_none() || waited >= gap {
                    self.selected = Some(next);
                    self.advanced = Instant::now();
                    ctx.request_repaint_after(gap);
                } else {
                    ctx.request_repaint_after(gap - waited);
                }
            } else if self.selected.is_none() {
                self.selected = Some(n - 1);
            }
            if self.applied == self.selected {
                return;
            }
            s.steps[self.selected.unwrap()].clone()
        };
        let first = self.applied.is_none();
        self.applied = self.selected;
        self.epoch += 1;
        let mut scales = vec![None; doc.model.tensors.len()];
        for (tensor, scale) in &step.inputs {
            scales[*tensor as usize] = Some(scale.clone());
        }
        doc.store.set_activations(Some(Arc::new(Activations { epoch: self.epoch, scales })));
        if first {
            mapping.display = Display::Contribution;
        }
    }

    /// One cell per head, layers left to right: how sharply the head focused (the largest
    /// share it gave to a single token). Click a cell to tint the tokens by that head.
    fn head_grid(&mut self, ui: &mut egui::Ui, att: &llm_microscope::infer::Attention, texts: &[String]) {
        if att.layers == 0 || att.heads == 0 {
            return;
        }
        let cell_h = (104.0 / att.heads as f32).clamp(3.0, 8.0);
        let cell_w = (360.0 / att.layers as f32).clamp(3.0, 8.0);
        let size = vec2(cell_w * att.layers as f32, cell_h * att.heads as f32);
        let (rect, response) = ui.allocate_exact_size(size, Sense::click());
        let painter = ui.painter_at(rect.expand(1.0));
        let lut = llm_microscope::mapping::lut(llm_microscope::mapping::Colormap::Inferno);
        let cell = |l: usize, h: usize| {
            egui::Rect::from_min_size(rect.min + vec2(l as f32 * cell_w, h as f32 * cell_h), vec2(cell_w, cell_h))
        };
        // The token each head looked at most, and how much.
        let peak = |l: usize, h: usize| {
            att.head(l, h)
                .iter()
                .copied()
                .enumerate()
                .fold((0, 0f32), |best, (i, w)| if w > best.1 { (i, w) } else { best })
        };
        for l in 0..att.layers {
            for h in 0..att.heads {
                let [r, g, b] = lut[(peak(l, h).1.clamp(0.0, 1.0) * 255.0) as usize];
                painter.rect_filled(cell(l, h), 0.0, Color32::from_rgb(r, g, b));
            }
        }
        let chosen = Stroke::new(1.0, Color32::WHITE);
        match (self.layer, self.head) {
            (Some(l), Some(h)) if l < att.layers && h < att.heads => {
                painter.rect_stroke(cell(l, h), 0.0, chosen, StrokeKind::Outside);
            }
            (Some(l), None) if l < att.layers => {
                let column = egui::Rect::from_min_max(cell(l, 0).min, cell(l, att.heads - 1).max);
                painter.rect_stroke(column, 0.0, chosen, StrokeKind::Outside);
            }
            (None, Some(h)) if h < att.heads => {
                let row = egui::Rect::from_min_max(cell(0, h).min, cell(att.layers - 1, h).max);
                painter.rect_stroke(row, 0.0, chosen, StrokeKind::Outside);
            }
            _ => {}
        }
        if let Some(p) = response.hover_pos() {
            let l = (((p.x - rect.left()) / cell_w) as usize).min(att.layers - 1);
            let h = (((p.y - rect.top()) / cell_h) as usize).min(att.heads - 1);
            let (at, share) = peak(l, h);
            let token = texts.get(at).map(String::as_str).unwrap_or("");
            response.clone().on_hover_text(format!(
                "Layer {l}, head {h}\nlooked most at token {at} “{token}”: {:.0} %\nClick to tint the tokens by this head.",
                share * 100.0
            ));
            painter.rect_stroke(cell(l, h), 0.0, Stroke::new(1.0, Color32::from_gray(200)), StrokeKind::Outside);
            if response.clicked() {
                (self.layer, self.head) =
                    if (self.layer, self.head) == (Some(l), Some(h)) { (None, None) } else { (Some(l), Some(h)) };
            }
        }
    }

    /// Whether the panel is out: always when pinned, otherwise while the pointer is on it or
    /// it is in use, and a moment longer.
    pub fn visible(&mut self, ctx: &egui::Context) -> bool {
        if self.pinned {
            self.shown = true;
            return true;
        }
        let over = ctx.pointer_latest_pos().is_some_and(|p| self.rect.expand(10.0).contains(p));
        // A drag that began on the panel (the speed slider, say) holds it until released.
        let down = ctx.input(|i| i.pointer.any_down());
        self.grabbed = down && (self.grabbed || (over && self.shown));
        let in_use = self.shown && (self.editing || self.grabbed || ctx.any_popup_open());
        if over || in_use {
            self.shown = true;
            self.away = None;
        } else if self.shown {
            let since = *self.away.get_or_insert_with(Instant::now);
            if since.elapsed() >= LINGER {
                self.shown = false;
                self.away = None;
            } else {
                ctx.request_repaint_after(LINGER - since.elapsed());
            }
        }
        self.shown
    }

    /// The strip shown in place of the panel while it is slid away.
    pub fn handle(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.strong("Run");
            if self.busy() {
                ui.spinner();
            }
            let count = self.token_count();
            let what = if count > 0 { format!("{count} tokens  ·  ") } else { String::new() };
            ui.weak(format!("{what}point here for the prompt, playback and attention"));
        });
        self.rect = ui.min_rect().with_min_x(ui.max_rect().left()).with_max_x(ui.max_rect().right());
    }

    pub fn ui(&mut self, ui: &mut egui::Ui, doc: &Doc) {
        self.contents(ui, doc);
        self.rect = ui.min_rect().with_min_x(ui.max_rect().left()).with_max_x(ui.max_rect().right());
    }

    fn contents(&mut self, ui: &mut egui::Ui, doc: &Doc) {
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.strong("Run");
            ui.weak("Feed a prompt through the model and see, token by token, which weights it used.");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if pin_button(ui, self.pinned).clicked() {
                    self.pinned = !self.pinned;
                }
            });
        });
        self.editing = false;
        if doc.model.format != "GGUF" {
            ui.weak("Running a model needs a GGUF file.");
            return;
        }
        let busy = self.busy();
        ui.horizontal(|ui| {
            let run = ui.add_enabled(!busy, egui::Button::new("  Run  "));
            if busy && ui.button("Stop").clicked() {
                self.stop();
            }
            ui.label("New tokens");
            ui.add(egui::DragValue::new(&mut self.new_tokens).range(0..=MAX_NEW_TOKENS));
            ui.checkbox(&mut self.chat, "Chat format").on_hover_text(
                "Wrap the prompt as one user message in ChatML (<|im_start|>user …). Only for models that \
                 have those tokens.",
            );
            let edit =
                ui.add(egui::TextEdit::singleline(&mut self.prompt).hint_text("Prompt").desired_width(f32::INFINITY));
            self.editing = edit.has_focus();
            let enter = edit.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
            if (run.clicked() || enter) && !busy && !self.prompt.is_empty() {
                self.start(doc.model.clone(), ui.ctx());
            }
        });

        let snapshot = {
            let guard = self.job.as_ref().map(|j| j.shared.lock().unwrap());
            let count = guard.as_ref().map_or(0, |s| s.steps.len());
            let finished = guard.as_ref().is_some_and(|s| matches!(s.state, State::Done | State::Failed(_)));
            ui.horizontal(|ui| {
                if self.follow && guard.is_some() {
                    if ui.button(" Pause ").clicked() {
                        self.follow = false;
                    }
                } else if ui
                    .add_enabled(count > 0, egui::Button::new("  Play  "))
                    .on_hover_text("Walk through the tokens one after the other. Starts again at the end.")
                    .clicked()
                {
                    if self.selected.is_some_and(|i| i + 1 >= count) {
                        self.selected = None;
                    }
                    self.follow = true;
                    self.advanced = Instant::now();
                }
                ui.label("Speed");
                ui.add(egui::Slider::new(&mut self.speed, SPEEDS).logarithmic(true).custom_formatter(|v, _| {
                    if v >= 1.0 { format!("{v:.1} tokens/s") } else { format!("{:.1} s per token", 1.0 / v) }
                }))
                .on_hover_text("How fast the selection moves from token to token while playing.");
                ui.checkbox(&mut self.crossfade, "Cross-fade").on_hover_text(
                    "Fade the canvas from one token's picture to the next instead of swapping them at once.",
                );
                if ui
                    .add_enabled(finished && count > 0, egui::Button::new("Export video…"))
                    .on_hover_text(
                        "Save the walk through the tokens as an MP4 file, at this speed and with this \
                         cross-fade setting. Shows the window as it is now, without the menu and status bars. \
                         Needs ffmpeg.",
                    )
                    .clicked()
                {
                    self.want_video = true;
                }
                ui.separator();
                match guard.as_deref() {
                    None => {
                        ui.weak(
                            "Works with Llama- and Qwen-style GGUF models, Qwen 3.5 included. One token takes one \
                             pass over the file.",
                        );
                    }
                    Some(s) => match &s.state {
                        State::Loading => {
                            ui.spinner();
                            ui.label("Reading the tokenizer…");
                        }
                        State::Failed(e) => {
                            ui.colored_label(Color32::from_rgb(255, 120, 110), e);
                        }
                        State::Running | State::Done => {
                            if matches!(s.state, State::Running) {
                                ui.spinner();
                            }
                            let mut text = format!("{count} tokens");
                            if s.seconds_per_token > 0.0 {
                                text += &format!("  ·  {:.2} s per token", s.seconds_per_token);
                            }
                            ui.weak(text);
                            ui.weak("  ·  click a token, or step with [ and ]");
                        }
                    },
                }
            });
            let selected = self.selected;
            guard.map(|s| (selected.and_then(|i| s.steps.get(i)).cloned(), s.texts.clone(), s.prompt_len))
        };
        let Some((step, texts, prompt_len)) = snapshot else { return };
        // How much the selected token looked at each token up to itself.
        let looked: Vec<f32> = step.as_ref().map(|st| st.attention.mean(self.layer, self.head)).unwrap_or_default();

        if let Some(step) = &step {
            let att = &step.attention;
            ui.horizontal(|ui| {
                ui.weak("Attention from the selected token:");
                ui.checkbox(&mut self.arcs, "arcs")
                    .on_hover_text("Draw an arc from the selected token to each token it looked at, thicker for more.");
                let name = |v: Option<usize>| v.map_or("all".to_string(), |v| v.to_string());
                egui::ComboBox::from_id_salt("att-layer")
                    .width(56.0)
                    .selected_text(format!("layer {}", name(self.layer)))
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.layer, None, "all layers");
                        for l in 0..att.layers {
                            ui.selectable_value(&mut self.layer, Some(l), format!("layer {l}"));
                        }
                    });
                egui::ComboBox::from_id_salt("att-head")
                    .width(56.0)
                    .selected_text(format!("head {}", name(self.head)))
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.head, None, "all heads");
                        for h in 0..att.heads {
                            ui.selectable_value(&mut self.head, Some(h), format!("head {h}"));
                        }
                    });
                if (self.layer.is_some() || self.head.is_some()) && ui.small_button("All").clicked() {
                    self.layer = None;
                    self.head = None;
                }
                ui.weak("Tokens are tinted by how much it looked at them; the grid shows every head.");
            });
        }

        let mut clicked = None;
        let mut chips: Vec<egui::Rect> = Vec::with_capacity(texts.len());
        ui.horizontal_top(|ui| {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Min), |ui| {
                if let Some(step) = &step {
                    self.head_grid(ui, &step.attention, &texts);
                }
                ui.with_layout(egui::Layout::top_down(egui::Align::Min), |ui| {
                    egui::ScrollArea::vertical().max_height(104.0).auto_shrink([false, true]).show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = vec2(2.0, 2.0);
                            for (i, text) in texts.iter().enumerate() {
                                let mut label = RichText::new(text).monospace();
                                let weight = looked.get(i).copied();
                                // Square root, so that small shares remain visible.
                                let t = weight.unwrap_or(0.0).clamp(0.0, 1.0).sqrt();
                                let mix = |a: u8, b: u8| (a as f32 + (b as f32 - a as f32) * t) as u8;
                                let fill = Color32::from_rgb(mix(38, 240), mix(40, 128), mix(46, 32));
                                label = label.color(if t > 0.55 {
                                    Color32::BLACK
                                } else if i < prompt_len {
                                    Color32::from_gray(170)
                                } else {
                                    Color32::from_gray(235)
                                });
                                let selected = self.selected == Some(i);
                                let stroke = if selected { Stroke::new(1.5, Color32::WHITE) } else { Stroke::NONE };
                                let chip = ui.add(egui::Button::new(label).fill(fill).stroke(stroke));
                                let chip = match weight {
                                    Some(w) => chip
                                        .on_hover_text(format!("{:.1} % of the selected token's attention", w * 100.0)),
                                    None => chip,
                                };
                                chips.push(chip.rect);
                                if chip.clicked() {
                                    clicked = Some(i);
                                }
                                if (self.follow || self.reveal) && selected {
                                    chip.scroll_to_me(None);
                                }
                            }
                            if self.arcs
                                && let Some(from) = self.selected.and_then(|i| chips.get(i).copied())
                            {
                                attention_arcs(ui.painter(), from, &chips, &looked);
                            }
                        });
                    });
                    if let Some(step) = &step {
                        let tok = self.engine.lock().unwrap().clone();
                        if let Some(engine) = tok {
                            let top: Vec<String> = step
                                .top
                                .iter()
                                .take(6)
                                .map(|(t, p)| {
                                    format!("{} {:.0}%", visible(&engine.tokenizer.token_text(*t)), p * 100.0)
                                })
                                .collect();
                            ui.horizontal_wrapped(|ui| {
                                ui.weak("Predicted next:");
                                ui.monospace(top.join("   "));
                            });
                        }
                    }
                });
            });
        });
        self.reveal = false;
        if let Some(i) = clicked {
            self.selected = Some(i);
            self.follow = false;
        }
    }
}
