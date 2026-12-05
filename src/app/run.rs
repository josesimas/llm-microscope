//! The run panel: feeds a prompt through the model on a background thread and lets the user
//! pick a token to see what it did to the weights.

use super::Doc;
use egui::{Color32, RichText};
use llm_microscope::infer::{Engine, Session, Step};
use llm_microscope::mapping::{Display, Mapping};
use llm_microscope::pyramid::Activations;
use llm_microscope::source::Model;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Longest prompt accepted, in tokens. Every token keeps a few megabytes of activations.
const MAX_PROMPT_TOKENS: usize = 256;
pub const MAX_NEW_TOKENS: usize = 256;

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
    /// Keep the newest token selected while the model is generating.
    follow: bool,
    /// The token whose activations the tile store currently holds.
    applied: Option<usize>,
    epoch: u32,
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
            applied: None,
            epoch: 0,
        }
    }
}

/// Token text with its whitespace made visible.
fn visible(text: &str) -> String {
    if text.is_empty() { "∅".into() } else { text.replace(' ', "·").replace('\n', "\\n").replace('\t', "\\t") }
}

impl Runner {
    /// Forgets everything about the model that was open.
    pub fn reset(&mut self) {
        self.stop();
        self.job = None;
        self.engine = Arc::default();
        self.selected = None;
        self.applied = None;
        self.follow = true;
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
    pub fn apply(&mut self, doc: &Doc, mapping: &mut Mapping) {
        let Some(job) = &self.job else { return };
        let step = {
            let s = job.shared.lock().unwrap();
            if s.steps.is_empty() {
                return;
            }
            if self.follow || self.selected.is_none_or(|i| i >= s.steps.len()) {
                self.selected = Some(s.steps.len() - 1);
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

    pub fn ui(&mut self, ui: &mut egui::Ui, doc: &Doc) {
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.strong("Run");
            ui.weak("Feed a prompt through the model and see, token by token, which weights it used.");
        });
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
            let enter = edit.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
            if (run.clicked() || enter) && !busy && !self.prompt.is_empty() {
                self.start(doc.model.clone(), ui.ctx());
            }
        });

        let Some(job) = &self.job else {
            ui.weak("Works with Llama- and Qwen-style GGUF models. One token takes one pass over the whole file.");
            return;
        };
        let s = job.shared.lock().unwrap();
        ui.horizontal(|ui| match &s.state {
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
                let mut text = format!("{} tokens", s.steps.len());
                if s.seconds_per_token > 0.0 {
                    text += &format!("  ·  {:.2} s per token", s.seconds_per_token);
                }
                ui.weak(text);
                ui.weak("  ·  click a token, or step with [ and ]");
            }
        });
        let mut clicked = None;
        egui::ScrollArea::vertical().max_height(96.0).auto_shrink([false, true]).show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(2.0, 2.0);
                for (i, text) in s.texts.iter().enumerate() {
                    let mut label = RichText::new(text).monospace();
                    if i < s.prompt_len {
                        label = label.color(Color32::from_gray(170));
                    }
                    let chip = ui.add(egui::Button::selectable(self.selected == Some(i), label));
                    if chip.clicked() {
                        clicked = Some(i);
                    }
                    if self.follow && i + 1 == s.texts.len() {
                        chip.scroll_to_me(None);
                    }
                }
            });
        });
        if let Some(step) = self.selected.and_then(|i| s.steps.get(i)) {
            let tok = self.engine.lock().unwrap().clone();
            if let Some(engine) = tok {
                let top: Vec<String> = step
                    .top
                    .iter()
                    .take(6)
                    .map(|(t, p)| format!("{} {:.0}%", visible(&engine.tokenizer.token_text(*t)), p * 100.0))
                    .collect();
                ui.horizontal_wrapped(|ui| {
                    ui.weak("Predicted next:");
                    ui.monospace(top.join("   "));
                });
            }
        }
        drop(s);
        if let Some(i) = clicked {
            self.selected = Some(i);
            self.follow = false;
        }
    }
}
