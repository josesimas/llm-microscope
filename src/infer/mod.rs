//! A small transformer forward pass that records what flows into every weight matrix.
//!
//! This is for looking, not for speed: weights are decoded from the mapped file every time
//! they are used, so nothing weight-sized is held in memory, and one token costs one pass
//! over the whole file. Supported are GGUF models of the plain Llama layout (RMS norm,
//! rotary positions, grouped-query attention, gated feed-forward) and its Qwen variants, with
//! a byte-level BPE tokenizer. That includes Qwen 3.5, where three blocks out of four replace
//! attention with a gated delta net: a small memory per head that every token writes to and
//! reads from, instead of looking back at the earlier tokens.
//!
//! For each token the engine keeps the input vector of every matrix it multiplied. The
//! viewer multiplies a matrix's columns by that vector to show, cell by cell, how much each
//! weight contributed for that token: `W[i][j] · x[j]`.

pub mod tokenizer;

use crate::decode::{DecodeKind, decode_range};
use crate::pyramid::Scale;
use crate::source::Model;
use crate::source::gguf::{self, MetaValue};
use anyhow::{Context, Result, bail};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::Arc;
use tokenizer::Tokenizer;

#[derive(Clone, Debug)]
pub struct Config {
    pub arch: String,
    pub layers: usize,
    pub width: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub rope_base: f32,
    /// Rotary pairs are `(i, i + rope_dims / 2)` instead of `(2i, 2i + 1)`.
    pub rope_split_halves: bool,
    /// How many numbers of each head are rotated, from the start; the rest are left alone.
    pub rope_dims: usize,
    /// For positions with several axes (time, height, width, extra): how many rotary pairs
    /// each axis has. Text only moves along the first three, which all carry its position.
    pub rope_sections: Option<[usize; 4]>,
    /// The shape of the gated delta nets, in models that have them.
    pub delta: Option<DeltaShape>,
}

/// The sizes of a gated delta net, the same in every block that has one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeltaShape {
    /// How many earlier tokens the convolution in front of the net sees, plus one.
    pub kernel: usize,
    /// Heads of queries and keys; value heads share them in turn.
    pub key_heads: usize,
    pub value_heads: usize,
    /// Numbers per head, for keys and values alike.
    pub head_dim: usize,
}

impl DeltaShape {
    fn key_dim(&self) -> usize {
        self.key_heads * self.head_dim
    }

    fn value_dim(&self) -> usize {
        self.value_heads * self.head_dim
    }

    /// Queries, keys and values side by side, as they pass through the convolution.
    fn mixed_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }
}

/// What mixes information between tokens in a block.
enum Mixer {
    Attention(Heads),
    Delta(Delta),
}

struct Heads {
    q: u32,
    k: u32,
    v: u32,
    o: u32,
    q_bias: Option<u32>,
    k_bias: Option<u32>,
    v_bias: Option<u32>,
    o_bias: Option<u32>,
    /// Per-head norms of queries and keys (Qwen3).
    q_norm: Option<u32>,
    k_norm: Option<u32>,
    /// The query matrix also makes, per head, a gate for what the head brings back (Qwen 3.5).
    gated: bool,
}

/// The matrices of a gated delta net.
struct Delta {
    /// Makes queries, keys and values in one go.
    qkv: u32,
    /// Makes the gate on the net's output.
    z: u32,
    /// Per channel of `qkv`'s output, the weights of the last `kernel` tokens.
    conv: u32,
    /// How fast each head forgets: `exp(a · softplus(alpha · x + dt))` of its memory is kept.
    alpha: u32,
    dt: u32,
    a: u32,
    /// How strongly each head writes.
    beta: u32,
    norm: u32,
    out: u32,
}

struct Block {
    attn_norm: u32,
    mixer: Mixer,
    ffn_norm: u32,
    gate: u32,
    up: u32,
    down: u32,
}

pub struct Engine {
    pub model: Arc<Model>,
    pub cfg: Config,
    pub tokenizer: Tokenizer,
    blocks: Vec<Block>,
    embed: u32,
    out_norm: u32,
    output: u32,
}

/// How much one token looked at each token so far, for every head of every layer. Layers
/// that do not look back (delta nets) have no weights: all zero.
#[derive(Clone, Debug, Default)]
pub struct Attention {
    pub layers: usize,
    pub heads: usize,
    /// Tokens that could be looked at: everything up to and including this one.
    pub seen: usize,
    /// `layers × heads × seen` weights; each head's weights sum to one.
    weights: Vec<f32>,
}

impl Attention {
    /// The weights of one head over tokens `0 .. seen`.
    pub fn head(&self, layer: usize, head: usize) -> &[f32] {
        let at = (layer * self.heads + head) * self.seen;
        &self.weights[at..at + self.seen]
    }

    /// Whether the layer looks at earlier tokens at all.
    pub fn looks(&self, layer: usize) -> bool {
        layer < self.layers && self.heads > 0 && self.head(layer, 0).iter().any(|w| *w != 0.0)
    }

    /// The average over the given layer and head, or over all of them where `None`. Layers
    /// that do not look back are left out of the average.
    pub fn mean(&self, layer: Option<usize>, head: Option<usize>) -> Vec<f32> {
        let mut out = vec![0f32; self.seen];
        let mut count = 0f32;
        for l in layer.map_or(0..self.layers, |l| l..l + 1) {
            if !self.looks(l) {
                continue;
            }
            for h in head.map_or(0..self.heads, |h| h..h + 1) {
                if h < self.heads {
                    out.iter_mut().zip(self.head(l, h)).for_each(|(o, w)| *o += w);
                    count += 1.0;
                }
            }
        }
        out.iter_mut().for_each(|o| *o /= count.max(1.0));
        out
    }
}

/// What the model did with one token.
pub struct Step {
    pub token: u32,
    pub attention: Attention,
    /// For each matrix used: what multiplied it. Columns for ordinary matrices, the looked-up
    /// row for the embedding.
    pub inputs: Vec<(u32, Scale)>,
    /// The most likely next tokens with their probabilities, best first.
    pub top: Vec<(u32, f32)>,
    /// The token's vector as it leaves each block, `layers × width` numbers.
    pub residual: Vec<f32>,
    /// Per block, how large what attention and the feed-forward network added to the token's
    /// vector was, relative to the vector they added it to.
    pub updates: Vec<[f32; 2]>,
}

/// What the model would predict from a token's vector part-way through the blocks.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LensCell {
    /// The most likely next token, and its probability.
    pub top: u32,
    pub p_top: f32,
    /// The probability of the token asked about.
    pub p_target: f32,
}

fn norm(x: &[f32]) -> f32 {
    x.iter().map(|v| v * v).sum::<f32>().sqrt()
}

impl Engine {
    pub fn new(model: Arc<Model>) -> Result<Self> {
        if model.format != "GGUF" {
            bail!("running a model needs a GGUF file (this is {})", model.format);
        }
        let meta = gguf::read_metadata(model.files.first().context("model has no files")?.all())?;
        let arch = meta.get("general.architecture").and_then(MetaValue::as_str).unwrap_or("").to_owned();
        let (rope_split_halves, hybrid) = match arch.as_str() {
            "llama" => (false, false),
            "qwen2" | "qwen3" => (true, false),
            "qwen35" => (true, true),
            "qwen35moe" => bail!(
                "architecture \"qwen35moe\" is not supported: its feed-forward layers are mixtures of experts \
                 (the dense Qwen 3.5 models, architecture \"qwen35\", are)"
            ),
            other => bail!("architecture {other:?} is not supported (only llama, qwen2, qwen3 and qwen35)"),
        };
        let num = |key: &str| meta.get(&format!("{arch}.{key}")).and_then(MetaValue::as_f64);
        let need = |key: &str| num(key).with_context(|| format!("{arch}.{key} is missing"));
        let width = need("embedding_length")? as usize;
        let heads = need("attention.head_count")? as usize;
        let kv_heads = num("attention.head_count_kv").map_or(heads, |v| v as usize);
        if heads == 0 || kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
            bail!("unusable attention head counts {heads} / {kv_heads}");
        }
        let head_dim = num("attention.key_length").map_or(width / heads, |v| v as usize);
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            bail!("unusable attention head size {head_dim}");
        }
        let rope_dims = num("rope.dimension_count").map_or(head_dim, |v| v as usize);
        if rope_dims == 0 || rope_dims > head_dim || !rope_dims.is_multiple_of(2) {
            bail!("unusable rotary size {rope_dims} for heads of {head_dim}");
        }
        let (mut rope_sections, mut delta) = (None, None);
        if hybrid {
            let key = format!("{arch}.rope.dimension_sections");
            let given = meta.get(&key).and_then(MetaValue::as_array).with_context(|| format!("{key} is missing"))?;
            let mut sections = [0usize; 4];
            for (s, v) in sections.iter_mut().zip(given) {
                *s = v.as_f64().with_context(|| format!("{key} is not a list of numbers"))? as usize;
            }
            if sections.iter().sum::<usize>() == 0 {
                bail!("{key} is empty");
            }
            rope_sections = Some(sections);
            let shape = DeltaShape {
                kernel: need("ssm.conv_kernel")? as usize,
                key_heads: need("ssm.group_count")? as usize,
                value_heads: need("ssm.time_step_rank")? as usize,
                head_dim: need("ssm.state_size")? as usize,
            };
            if shape.kernel == 0 || shape.key_heads == 0 || shape.value_heads == 0 || shape.head_dim == 0 {
                bail!("unusable delta net sizes {shape:?}");
            }
            if num("ssm.inner_size").is_some_and(|v| v as usize != shape.value_dim()) {
                bail!("delta net keys and values of different sizes are not supported");
            }
            delta = Some(shape);
        }
        let cfg = Config {
            layers: need("block_count")? as usize,
            width,
            heads,
            kv_heads,
            head_dim,
            eps: num("attention.layer_norm_rms_epsilon").unwrap_or(1e-5) as f32,
            rope_base: num("rope.freq_base").unwrap_or(10000.0) as f32,
            rope_split_halves,
            rope_dims,
            rope_sections,
            delta,
            arch,
        };

        let names: HashMap<&str, u32> =
            model.tensors.iter().enumerate().map(|(i, t)| (t.name.as_str(), i as u32)).collect();
        let find = |name: &str| names.get(name).copied();
        // A matrix with `outputs` rows and `inputs` columns, or a vector of `outputs`.
        let get = |name: &str, outputs: usize, inputs: usize| -> Result<u32> {
            let i = find(name).with_context(|| format!("tensor {name} is missing"))?;
            let t = &model.tensors[i as usize];
            let shape: &[u64] = if inputs == 0 { &[outputs as u64] } else { &[outputs as u64, inputs as u64] };
            if t.shape != shape {
                bail!("tensor {name} has shape {}, expected {shape:?}", t.shape_string());
            }
            if !t.drawable() {
                bail!("tensor {name} has type {}, which cannot be decoded", t.dtype.name());
            }
            Ok(i)
        };
        let (q_dim, kv_dim) = (cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim);
        let mut blocks = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let n = |s: &str| format!("blk.{l}.{s}");
            let bias = |s: &str, len: usize| find(&n(s)).map(|_| get(&n(s), len, 0)).transpose();
            // The feed-forward width is whatever the file uses.
            let down =
                find(&n("ffn_down.weight")).with_context(|| format!("tensor {} is missing", n("ffn_down.weight")))?;
            let ffn = model.tensors[down as usize].cols as usize;
            // Blocks with a delta net are told apart by what the file holds for them.
            let mixer = match cfg.delta.filter(|_| find(&n("ssm_conv1d.weight")).is_some()) {
                Some(s) => Mixer::Delta(Delta {
                    qkv: get(&n("attn_qkv.weight"), s.mixed_dim(), width)?,
                    z: get(&n("attn_gate.weight"), s.value_dim(), width)?,
                    conv: get(&n("ssm_conv1d.weight"), s.mixed_dim(), s.kernel)?,
                    alpha: get(&n("ssm_alpha.weight"), s.value_heads, width)?,
                    dt: get(&n("ssm_dt.bias"), s.value_heads, 0)?,
                    a: get(&n("ssm_a"), s.value_heads, 0)?,
                    beta: get(&n("ssm_beta.weight"), s.value_heads, width)?,
                    norm: get(&n("ssm_norm.weight"), s.head_dim, 0)?,
                    out: get(&n("ssm_out.weight"), width, s.value_dim())?,
                }),
                None => {
                    // With a gate, the query matrix makes twice as much per head.
                    let q_rows = if hybrid { 2 * q_dim } else { q_dim };
                    Mixer::Attention(Heads {
                        q: get(&n("attn_q.weight"), q_rows, width)?,
                        k: get(&n("attn_k.weight"), kv_dim, width)?,
                        v: get(&n("attn_v.weight"), kv_dim, width)?,
                        o: get(&n("attn_output.weight"), width, q_dim)?,
                        q_bias: bias("attn_q.bias", q_rows)?,
                        k_bias: bias("attn_k.bias", kv_dim)?,
                        v_bias: bias("attn_v.bias", kv_dim)?,
                        o_bias: bias("attn_output.bias", width)?,
                        q_norm: bias("attn_q_norm.weight", cfg.head_dim)?,
                        k_norm: bias("attn_k_norm.weight", cfg.head_dim)?,
                        gated: hybrid,
                    })
                }
            };
            let ffn_norm = if hybrid { "post_attention_norm.weight" } else { "ffn_norm.weight" };
            blocks.push(Block {
                attn_norm: get(&n("attn_norm.weight"), width, 0)?,
                mixer,
                ffn_norm: get(&n(ffn_norm), width, 0)?,
                gate: get(&n("ffn_gate.weight"), ffn, width)?,
                up: get(&n("ffn_up.weight"), ffn, width)?,
                down: get(&n("ffn_down.weight"), width, ffn)?,
            });
        }
        let embed = find("token_embd.weight").context("tensor token_embd.weight is missing")?;
        let vocab = model.tensors[embed as usize].rows as usize;
        let embed = get("token_embd.weight", vocab, width)?;
        // Without a separate output matrix the embedding is used for both.
        let output = if find("output.weight").is_some() { get("output.weight", vocab, width)? } else { embed };
        let out_norm = get("output_norm.weight", width, 0)?;
        let tokenizer = Tokenizer::from_metadata(&meta)?;
        if tokenizer.vocab_size() != vocab {
            bail!("tokenizer has {} tokens but the embedding has {vocab} rows", tokenizer.vocab_size());
        }
        Ok(Self { model, cfg, tokenizer, blocks, embed, out_norm, output })
    }

    /// The table that turns tokens into vectors.
    pub fn embedding(&self) -> u32 {
        self.embed
    }

    /// The matrix that brings the feed-forward features of a block back to the model's width.
    /// Its columns are the block's neurons.
    pub fn ffn_down(&self, block: usize) -> Option<u32> {
        self.blocks.get(block).map(|b| b.down)
    }

    /// The feed-forward neuron a weight belongs to, as block and number: the column of the
    /// block's down matrix, or the row of its up or gate matrix.
    pub fn neuron_at(&self, tensor: u32, row: u64, col: u64) -> Option<(usize, usize)> {
        self.blocks.iter().enumerate().find_map(|(i, b)| {
            if tensor == b.down {
                Some((i, col as usize))
            } else if tensor == b.up || tensor == b.gate {
                Some((i, row as usize))
            } else {
                None
            }
        })
    }

    fn vector(&self, tensor: u32) -> Result<Vec<f32>> {
        let meta = &self.model.tensors[tensor as usize];
        let mut out = vec![0.0; meta.count as usize];
        decode_range(self.model.tensor_bytes(meta)?, meta.dtype, DecodeKind::Values, 0, &mut out)?;
        Ok(out)
    }

    /// `y = W x` for `count` input vectors laid end to end, plus an optional bias. Each row
    /// of the matrix is decoded once and used for every input.
    fn matmul(&self, tensor: u32, bias: Option<u32>, x: &[f32], count: usize) -> Result<Vec<f32>> {
        let meta = &self.model.tensors[tensor as usize];
        let (rows, cols) = (meta.rows as usize, meta.cols as usize);
        debug_assert_eq!(x.len(), count * cols);
        let bytes = self.model.tensor_bytes(meta)?;
        let dtype = meta.dtype;
        // Row-major by output first, so that rows can be filled in parallel.
        let mut by_row = vec![0f32; rows * count];
        by_row.par_chunks_mut(count).enumerate().try_for_each_init(
            || vec![0f32; cols],
            |w, (r, out)| -> Result<()> {
                decode_range(bytes, dtype, DecodeKind::Values, (r * cols) as u64, w)?;
                for (o, xi) in out.iter_mut().zip(x.chunks_exact(cols)) {
                    *o = dot(w, xi);
                }
                Ok(())
            },
        )?;
        let bias = bias.map(|b| self.vector(b)).transpose()?;
        let mut y = vec![0f32; count * rows];
        for (t, yt) in y.chunks_exact_mut(rows).enumerate() {
            for (r, v) in yt.iter_mut().enumerate() {
                *v = by_row[r * count + t] + bias.as_ref().map_or(0.0, |b| b[r]);
            }
        }
        Ok(y)
    }

    /// Normalises each `gain.len()`-long piece of `x` to unit root-mean-square, times `gain`.
    fn rms_norm(&self, x: &[f32], gain: &[f32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(x.len());
        for piece in x.chunks_exact(gain.len()) {
            let mean_sq = piece.iter().map(|v| v * v).sum::<f32>() / piece.len() as f32;
            let scale = 1.0 / (mean_sq + self.cfg.eps).sqrt();
            out.extend(piece.iter().zip(gain).map(|(v, g)| v * scale * g));
        }
        out
    }

    /// The logit lens: for each of the `width`-long vectors in `residuals`, taken from anywhere
    /// between the blocks, what the output end of the model makes of it. `targets` names, per
    /// vector, a token whose probability is wanted as well.
    pub fn lens(&self, residuals: &[f32], targets: &[u32]) -> Result<Vec<LensCell>> {
        #[derive(Clone, Copy)]
        struct Acc {
            best: f32,
            top: u32,
            /// The sum of exp(logit) so far is `sum × exp(peak)`.
            peak: f32,
            sum: f64,
            target: f32,
        }
        let h = self.rms_norm(residuals, &self.vector(self.out_norm)?);
        let meta = &self.model.tensors[self.output as usize];
        let (rows, cols) = (meta.rows as usize, meta.cols as usize);
        let count = targets.len();
        if h.len() != count * cols {
            bail!("{} numbers for {count} vectors of {cols}", h.len());
        }
        let bytes = self.model.tensor_bytes(meta)?;
        let empty =
            Acc { best: f32::NEG_INFINITY, top: 0, peak: f32::NEG_INFINITY, sum: 0.0, target: f32::NEG_INFINITY };
        let accs = (0..rows)
            .into_par_iter()
            .try_fold(
                || (vec![0f32; cols], vec![empty; count]),
                |(mut w, mut accs), r| -> Result<_> {
                    decode_range(bytes, meta.dtype, DecodeKind::Values, (r * cols) as u64, &mut w)?;
                    for ((a, x), &target) in accs.iter_mut().zip(h.chunks_exact(cols)).zip(targets) {
                        let v = dot(&w, x);
                        if v > a.best {
                            (a.best, a.top) = (v, r as u32);
                        }
                        if v > a.peak {
                            a.sum = a.sum * ((a.peak - v) as f64).exp() + 1.0;
                            a.peak = v;
                        } else {
                            a.sum += ((v - a.peak) as f64).exp();
                        }
                        if target as usize == r {
                            a.target = v;
                        }
                    }
                    Ok((w, accs))
                },
            )
            .map(|r| r.map(|(_, accs)| accs))
            .try_reduce(
                || vec![empty; count],
                |mut a, b| {
                    for (a, b) in a.iter_mut().zip(&b) {
                        let peak = a.peak.max(b.peak);
                        let part = |x: &Acc| if x.sum > 0.0 { x.sum * ((x.peak - peak) as f64).exp() } else { 0.0 };
                        a.sum = part(a) + part(b);
                        a.peak = peak;
                        if b.best > a.best || (b.best == a.best && b.top < a.top) {
                            (a.best, a.top) = (b.best, b.top);
                        }
                        a.target = a.target.max(b.target);
                    }
                    Ok(a)
                },
            )?;
        let share = |a: &Acc, v: f32| (((v - a.peak) as f64).exp() / a.sum.max(1e-300)) as f32;
        Ok(accs
            .iter()
            .map(|a| LensCell { top: a.top, p_top: share(a, a.best), p_target: share(a, a.target) })
            .collect())
    }

    /// Rotates one head's vector to position `pos`.
    fn rope(&self, head: &mut [f32], pos: usize) {
        let d = self.cfg.rope_dims;
        for i in 0..d / 2 {
            if let Some(sections) = self.cfg.rope_sections {
                // The axes take the pairs in turn; a pair beyond its axis's share belongs to
                // the extra axis, along which text does not move.
                let sector = i % sections.iter().sum::<usize>();
                if sector >= 3 * sections[sector % 3] {
                    continue;
                }
            }
            let angle = pos as f32 * self.cfg.rope_base.powf(-2.0 * i as f32 / d as f32);
            let (sin, cos) = angle.sin_cos();
            let (a, b) = if self.cfg.rope_split_halves { (i, i + d / 2) } else { (2 * i, 2 * i + 1) };
            let (x0, x1) = (head[a], head[b]);
            head[a] = x0 * cos - x1 * sin;
            head[b] = x0 * sin + x1 * cos;
        }
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    // Eight running sums, so that the compiler can use wide vector instructions.
    let mut acc = [0f32; 8];
    let (ca, ra) = a.as_chunks::<8>();
    let (cb, rb) = b.as_chunks::<8>();
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum::<f32>() + ra.iter().zip(rb).map(|(x, y)| x * y).sum::<f32>()
}

/// Splits `count` vectors laid end to end into shared column vectors.
fn rows_of(x: &[f32], len: usize) -> Vec<Arc<[f32]>> {
    x.chunks_exact(len).map(Arc::from).collect()
}

/// Notes, for each token, the `len`-long piece of `x` that is about to multiply `tensor`.
fn record(steps: &mut [Step], tensor: u32, x: &[f32], len: usize) {
    for (s, v) in steps.iter_mut().zip(rows_of(x, len)) {
        s.inputs.push((tensor, Scale::Cols(v)));
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

/// What one token does to one head of a gated delta net.
struct Touch<'a> {
    query: &'a [f32],
    key: &'a [f32],
    value: &'a [f32],
    /// The share of the memory that survives this token.
    keep: f32,
    /// How much of the correction is written.
    write: f32,
}

/// One token passing one head of a gated delta net. `memory` maps keys to values: row `j`
/// holds, per key number, what it adds to value number `j`. The token first fades the memory,
/// then corrects it towards answering its key with its value, and last reads it with its
/// query into `out`.
fn delta_step(memory: &mut [f32], touch: &Touch, out: &mut [f32]) {
    let size = touch.value.len();
    let scale = 1.0 / (size as f32).sqrt();
    for ((row, value), o) in memory.chunks_exact_mut(size).zip(touch.value).zip(out) {
        row.iter_mut().for_each(|m| *m *= touch.keep);
        let correction = (value - dot(row, touch.key)) * touch.write;
        row.iter_mut().zip(touch.key).for_each(|(m, k)| *m += k * correction);
        *o = dot(row, touch.query) * scale;
    }
}

/// What a delta net remembers between calls.
#[derive(Clone, Default)]
struct DeltaState {
    /// What the last `kernel - 1` tokens put into the convolution, oldest first.
    recent: Vec<f32>,
    /// The memory of every value head.
    memory: Vec<f32>,
}

/// A run of the model over a growing sequence of tokens.
pub struct Session {
    pub engine: Arc<Engine>,
    /// Keys and values of every token so far, per layer.
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    /// The delta net of each layer that has one.
    deltas: Vec<DeltaState>,
    len: usize,
}

/// How many of the most likely next tokens are kept per step.
pub const TOP_TOKENS: usize = 8;

impl Session {
    pub fn new(engine: Arc<Engine>) -> Self {
        let layers = engine.cfg.layers;
        let deltas = engine
            .blocks
            .iter()
            .map(|b| match (&b.mixer, engine.cfg.delta) {
                (Mixer::Delta(_), Some(s)) => DeltaState {
                    recent: vec![0.0; (s.kernel - 1) * s.mixed_dim()],
                    memory: vec![0.0; s.value_dim() * s.head_dim],
                },
                _ => DeltaState::default(),
            })
            .collect();
        Self { engine, keys: vec![Vec::new(); layers], values: vec![Vec::new(); layers], deltas, len: 0 }
    }

    /// Number of tokens fed so far.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Runs the model over `tokens`, continuing from everything fed before.
    pub fn feed(&mut self, tokens: &[u32]) -> Result<Vec<Step>> {
        let e = self.engine.clone();
        let cfg = &e.cfg;
        let (n, d) = (tokens.len(), cfg.width);
        if n == 0 {
            return Ok(Vec::new());
        }
        let mut steps: Vec<Step> = tokens
            .iter()
            .map(|&token| Step {
                token,
                attention: Attention::default(),
                inputs: Vec::new(),
                top: Vec::new(),
                residual: Vec::with_capacity(cfg.layers * d),
                updates: Vec::with_capacity(cfg.layers),
            })
            .collect();
        for (i, step) in steps.iter_mut().enumerate() {
            let seen = self.len + i + 1;
            step.attention = Attention {
                layers: cfg.layers,
                heads: cfg.heads,
                seen,
                weights: Vec::with_capacity(cfg.layers * cfg.heads * seen),
            };
        }
        // Embedding lookup.
        let embed = &e.model.tensors[e.embed as usize];
        let embed_bytes = e.model.tensor_bytes(embed)?;
        let mut x = vec![0f32; n * d];
        for ((row, &token), step) in x.chunks_exact_mut(d).zip(tokens).zip(&mut steps) {
            if token as u64 >= embed.rows {
                bail!("token {token} is outside the vocabulary");
            }
            decode_range(embed_bytes, embed.dtype, DecodeKind::Values, token as u64 * d as u64, row)?;
            step.inputs.push((e.embed, Scale::Row(token as u64)));
        }

        for (l, b) in e.blocks.iter().enumerate() {
            // ---- attention, or a delta net in its place ----
            let h = e.rms_norm(&x, &e.vector(b.attn_norm)?);
            let attn = match &b.mixer {
                Mixer::Attention(m) => self.attend(l, m, &h, &mut steps)?,
                Mixer::Delta(m) => self.recall(l, m, &h, &mut steps)?,
            };
            let attn_share: Vec<f32> =
                x.chunks_exact(d).zip(attn.chunks_exact(d)).map(|(x, a)| norm(a) / norm(x).max(1e-20)).collect();
            x.iter_mut().zip(&attn).for_each(|(x, a)| *x += a);

            // ---- feed-forward ----
            let h = e.rms_norm(&x, &e.vector(b.ffn_norm)?);
            record(&mut steps, b.gate, &h, d);
            record(&mut steps, b.up, &h, d);
            let gate = e.matmul(b.gate, None, &h, n)?;
            let up = e.matmul(b.up, None, &h, n)?;
            let act: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
            record(&mut steps, b.down, &act, act.len() / n);
            let ffn = e.matmul(b.down, None, &act, n)?;
            for (i, step) in steps.iter_mut().enumerate() {
                let (xi, fi) = (&x[i * d..(i + 1) * d], &ffn[i * d..(i + 1) * d]);
                step.updates.push([attn_share[i], norm(fi) / norm(xi).max(1e-20)]);
            }
            x.iter_mut().zip(&ffn).for_each(|(x, f)| *x += f);
            for (step, xi) in steps.iter_mut().zip(x.chunks_exact(d)) {
                step.residual.extend_from_slice(xi);
            }
        }
        self.len += n;

        // ---- next-token probabilities ----
        let h = e.rms_norm(&x, &e.vector(e.out_norm)?);
        if e.output != e.embed {
            record(&mut steps, e.output, &h, d);
        }
        let logits = e.matmul(e.output, None, &h, n)?;
        let vocab = logits.len() / n;
        for (step, l) in steps.iter_mut().zip(logits.chunks_exact(vocab)) {
            let max = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let total: f32 = l.iter().map(|v| (v - max).exp()).sum();
            let mut order: Vec<u32> = (0..vocab as u32).collect();
            let keep = TOP_TOKENS.min(vocab);
            order.select_nth_unstable_by(keep - 1, |a, b| l[*b as usize].total_cmp(&l[*a as usize]));
            order.truncate(keep);
            order.sort_by(|a, b| l[*b as usize].total_cmp(&l[*a as usize]));
            step.top = order.into_iter().map(|i| (i, (l[i as usize] - max).exp() / total)).collect();
        }
        Ok(steps)
    }

    /// Attention of layer `l` for the new tokens, whose normalised vectors are `h`: what it
    /// adds to each of them.
    fn attend(&mut self, l: usize, m: &Heads, h: &[f32], steps: &mut [Step]) -> Result<Vec<f32>> {
        let e = self.engine.clone();
        let cfg = &e.cfg;
        let (n, d, hd) = (steps.len(), cfg.width, cfg.head_dim);
        let kv_dim = cfg.kv_heads * hd;
        for t in [m.q, m.k, m.v] {
            record(steps, t, h, d);
        }
        let mut q = e.matmul(m.q, m.q_bias, h, n)?;
        let mut k = e.matmul(m.k, m.k_bias, h, n)?;
        let v = e.matmul(m.v, m.v_bias, h, n)?;
        // Per head, the query and then the gate.
        let gate: Option<Vec<f32>> = m.gated.then(|| {
            let both = std::mem::take(&mut q);
            let mut gate = Vec::with_capacity(both.len() / 2);
            for pair in both.chunks_exact(2 * hd) {
                q.extend_from_slice(&pair[..hd]);
                gate.extend(pair[hd..].iter().map(|g| sigmoid(*g)));
            }
            gate
        });
        if let Some(g) = m.q_norm {
            q = e.rms_norm(&q, &e.vector(g)?);
        }
        if let Some(g) = m.k_norm {
            k = e.rms_norm(&k, &e.vector(g)?);
        }
        for (i, head) in q.chunks_exact_mut(hd).enumerate() {
            e.rope(head, self.len + i / cfg.heads);
        }
        for (i, head) in k.chunks_exact_mut(hd).enumerate() {
            e.rope(head, self.len + i / cfg.kv_heads);
        }
        self.keys[l].extend_from_slice(&k);
        self.values[l].extend_from_slice(&v);
        let (keys, values) = (&self.keys[l], &self.values[l]);

        let mut mixed = vec![0f32; n * cfg.heads * hd];
        let group = cfg.heads / cfg.kv_heads;
        let scale = 1.0 / (hd as f32).sqrt();
        let start = self.len;
        let looked: Vec<Vec<f32>> = mixed
            .par_chunks_mut(hd)
            .enumerate()
            .map(|(i, out)| {
                let (t, head) = (i / cfg.heads, i % cfg.heads);
                let kv = head / group;
                let query = &q[i * hd..(i + 1) * hd];
                // Each token attends to itself and everything before it.
                let seen = start + t + 1;
                let mut scores: Vec<f32> =
                    (0..seen).map(|s| dot(query, &keys[s * kv_dim + kv * hd..][..hd]) * scale).collect();
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut total = 0.0;
                for s in &mut scores {
                    *s = (*s - max).exp();
                    total += *s;
                }
                for (s, p) in scores.iter_mut().enumerate() {
                    let value = &values[s * kv_dim + kv * hd..][..hd];
                    *p /= total;
                    for (o, v) in out.iter_mut().zip(value) {
                        *o += *p * v;
                    }
                }
                scores
            })
            .collect();
        for (i, weights) in looked.iter().enumerate() {
            steps[i / cfg.heads].attention.weights.extend_from_slice(weights);
        }
        if let Some(gate) = &gate {
            mixed.iter_mut().zip(gate).for_each(|(x, g)| *x *= g);
        }
        record(steps, m.o, &mixed, cfg.heads * hd);
        e.matmul(m.o, m.o_bias, &mixed, n)
    }

    /// The gated delta net of layer `l` for the new tokens, whose normalised vectors are `h`:
    /// what it adds to each of them.
    fn recall(&mut self, l: usize, m: &Delta, h: &[f32], steps: &mut [Step]) -> Result<Vec<f32>> {
        let e = self.engine.clone();
        let cfg = &e.cfg;
        let shape = cfg.delta.context("this model has no delta nets")?;
        let (n, d, hd) = (steps.len(), cfg.width, shape.head_dim);
        let (key_dim, value_dim, mixed_dim) = (shape.key_dim(), shape.value_dim(), shape.mixed_dim());
        for t in [m.qkv, m.z, m.alpha, m.beta] {
            record(steps, t, h, d);
        }
        let fresh = e.matmul(m.qkv, None, h, n)?;
        let z = e.matmul(m.z, None, h, n)?;
        let alpha = e.matmul(m.alpha, None, h, n)?;
        let beta = e.matmul(m.beta, None, h, n)?;
        let (dt, a) = (e.vector(m.dt)?, e.vector(m.a)?);
        let state = &mut self.deltas[l];

        // Every channel is blended with its own values at the tokens just before.
        let taps = e.vector(m.conv)?;
        let mut line = std::mem::take(&mut state.recent);
        line.extend_from_slice(&fresh);
        let mut mixed = vec![0f32; n * mixed_dim];
        mixed.par_chunks_mut(mixed_dim).enumerate().for_each(|(t, out)| {
            for (c, (o, w)) in out.iter_mut().zip(taps.chunks_exact(shape.kernel)).enumerate() {
                let sum: f32 = w.iter().enumerate().map(|(j, w)| line[(t + j) * mixed_dim + c] * w).sum();
                *o = silu(sum);
            }
        });
        state.recent = line.split_off(n * mixed_dim);
        // Queries and keys only keep their direction.
        for token in mixed.chunks_exact_mut(mixed_dim) {
            for head in token[..2 * key_dim].chunks_exact_mut(hd) {
                let scale = 1.0 / (head.iter().map(|v| v * v).sum::<f32>() + cfg.eps).sqrt();
                head.iter_mut().for_each(|v| *v *= scale);
            }
        }

        // Each value head has its own memory, and uses the queries and keys of one key head.
        let read: Vec<Vec<f32>> = state
            .memory
            .par_chunks_mut(hd * hd)
            .enumerate()
            .map(|(head, memory)| {
                let from = (head % shape.key_heads) * hd;
                let mut out = vec![0f32; n * hd];
                for (t, (token, o)) in mixed.chunks_exact(mixed_dim).zip(out.chunks_exact_mut(hd)).enumerate() {
                    let at = t * shape.value_heads + head;
                    let touch = Touch {
                        query: &token[from..from + hd],
                        key: &token[key_dim + from..][..hd],
                        value: &token[2 * key_dim + head * hd..][..hd],
                        keep: (softplus(alpha[at] + dt[head]) * a[head]).exp(),
                        write: sigmoid(beta[at]),
                    };
                    delta_step(memory, &touch, o);
                }
                out
            })
            .collect();

        // What was read is normalised per head and gated.
        let gain = e.vector(m.norm)?;
        let mut gated = vec![0f32; n * value_dim];
        for (i, out) in gated.chunks_exact_mut(hd).enumerate() {
            let (t, head) = (i / shape.value_heads, i % shape.value_heads);
            let normed = e.rms_norm(&read[head][t * hd..(t + 1) * hd], &gain);
            for ((o, v), z) in out.iter_mut().zip(&normed).zip(&z[i * hd..]) {
                *o = v * silu(*z);
            }
        }
        // A delta net looks at no earlier token directly.
        for step in steps.iter_mut() {
            let blank = cfg.heads * step.attention.seen;
            step.attention.weights.resize(step.attention.weights.len() + blank, 0.0);
        }
        record(steps, m.out, &gated, value_dim);
        e.matmul(m.out, None, &gated, n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::gguf::build;

    /// A two-layer model with random weights and the tokenizer of the tokenizer tests. The
    /// Qwen 3.5 one has four layers, the last of them with attention.
    fn tiny(arch: &str, tied: bool) -> (tempfile::TempDir, Arc<Engine>) {
        let hybrid = arch == "qwen35";
        let (width, heads, kv, hd, ffn) = (16usize, 4usize, 2usize, 4usize, 24usize);
        let layers = if hybrid { 4usize } else { 2 };
        // Delta nets: two key heads and four value heads of six numbers, three tokens blended.
        let (key_heads, value_heads, state, kernel) = (2usize, 4usize, 6usize, 3usize);
        let mut meta = tokenizer::tests::tiny_metadata();
        let vocab = meta["tokenizer.ggml.tokens"].as_array().unwrap().len();
        meta.insert("general.architecture".into(), MetaValue::Str(arch.into()));
        for (k, v) in [
            ("block_count", layers),
            ("embedding_length", width),
            ("attention.head_count", heads),
            ("attention.head_count_kv", kv),
            ("attention.key_length", hd),
        ] {
            meta.insert(format!("{arch}.{k}"), MetaValue::U32(v as u32));
        }
        if hybrid {
            for (k, v) in [
                ("rope.dimension_count", 2),
                ("ssm.conv_kernel", kernel),
                ("ssm.state_size", state),
                ("ssm.group_count", key_heads),
                ("ssm.time_step_rank", value_heads),
                ("ssm.inner_size", value_heads * state),
            ] {
                meta.insert(format!("{arch}.{k}"), MetaValue::U32(v as u32));
            }
            let sections = [1u32, 0, 0, 0].map(MetaValue::U32).to_vec();
            meta.insert(format!("{arch}.rope.dimension_sections"), MetaValue::Array(sections));
        }
        let mut rng = 0x2545F4914F6CDD1Du64;
        let mut tensors: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::new();
        let mut add = |name: String, shape: &[usize], around: f32| {
            let n: usize = shape.iter().product();
            let data: Vec<u8> = (0..n)
                .flat_map(|_| {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    (around + ((rng >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.6).to_le_bytes()
                })
                .collect();
            tensors.push((name, shape.iter().map(|&d| d as u64).collect(), data));
        };
        add("token_embd.weight".into(), &[vocab, width], 0.0);
        if !tied {
            add("output.weight".into(), &[vocab, width], 0.0);
        }
        add("output_norm.weight".into(), &[width], 1.0);
        for l in 0..layers {
            let n = |s: &str| format!("blk.{l}.{s}");
            add(n("attn_norm.weight"), &[width], 1.0);
            if hybrid && l != layers - 1 {
                let (keys, values) = (key_heads * state, value_heads * state);
                add(n("attn_qkv.weight"), &[2 * keys + values, width], 0.0);
                add(n("attn_gate.weight"), &[values, width], 0.0);
                add(n("ssm_conv1d.weight"), &[2 * keys + values, kernel], 0.3);
                add(n("ssm_alpha.weight"), &[value_heads, width], 0.0);
                add(n("ssm_dt.bias"), &[value_heads], 0.0);
                add(n("ssm_a"), &[value_heads], -0.5);
                add(n("ssm_beta.weight"), &[value_heads, width], 0.0);
                add(n("ssm_norm.weight"), &[state], 1.0);
                add(n("ssm_out.weight"), &[width, values], 0.0);
            } else {
                add(n("attn_q.weight"), &[if hybrid { 2 } else { 1 } * heads * hd, width], 0.0);
                add(n("attn_k.weight"), &[kv * hd, width], 0.0);
                add(n("attn_v.weight"), &[kv * hd, width], 0.0);
                add(n("attn_output.weight"), &[width, heads * hd], 0.0);
                if arch == "qwen3" || hybrid {
                    add(n("attn_q_norm.weight"), &[hd], 1.0);
                    add(n("attn_k_norm.weight"), &[hd], 1.0);
                }
            }
            add(n(if hybrid { "post_attention_norm.weight" } else { "ffn_norm.weight" }), &[width], 1.0);
            add(n("ffn_gate.weight"), &[ffn, width], 0.0);
            add(n("ffn_up.weight"), &[ffn, width], 0.0);
            add(n("ffn_down.weight"), &[width, ffn], 0.0);
        }
        let meta: Vec<(&str, MetaValue)> = meta.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
        let borrowed: Vec<(&str, &[u64], u32, &[u8])> =
            tensors.iter().map(|(n, s, d)| (n.as_str(), s.as_slice(), 0, d.as_slice())).collect();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tiny.gguf");
        std::fs::write(&path, build(&meta, &borrowed)).unwrap();
        let engine = Engine::new(Arc::new(Model::open(&path).unwrap())).unwrap();
        (dir, Arc::new(engine))
    }

    #[test]
    fn one_by_one_matches_all_at_once() {
        for (arch, tied) in [("llama", false), ("qwen3", true)] {
            let (_dir, engine) = tiny(arch, tied);
            let tokens = engine.tokenizer.encode("hello hello, hi<|end|>");
            assert!(tokens.len() >= 6);
            let batch = Session::new(engine.clone()).feed(&tokens).unwrap();
            let mut session = Session::new(engine.clone());
            let single: Vec<Step> = tokens.iter().map(|&t| session.feed(&[t]).unwrap().remove(0)).collect();
            assert_eq!(session.len(), tokens.len());
            for (a, b) in batch.iter().zip(&single) {
                assert_eq!(a.token, b.token);
                assert_eq!(a.top.len(), TOP_TOKENS);
                assert_eq!(a.top[0].0, b.top[0].0, "{arch}");
                for ((_, p), (_, q)) in a.top.iter().zip(&b.top) {
                    assert!((p - q).abs() < 1e-5, "{arch}: {p} vs {q}");
                }
                assert!(a.top.windows(2).all(|w| w[0].1 >= w[1].1));
                // Attention of every head is a distribution over the tokens seen so far.
                let att = &a.attention;
                assert_eq!((att.layers, att.heads), (2, 4));
                for (l, h) in [(0, 0), (1, 3)] {
                    let w = att.head(l, h);
                    assert_eq!(w.len(), att.seen);
                    assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-5);
                    assert!(w.iter().zip(b.attention.head(l, h)).all(|(x, y)| (x - y).abs() < 1e-5));
                }
                assert!((att.mean(None, None).iter().sum::<f32>() - 1.0).abs() < 1e-5);
                // The embedding row, seven matrices per layer, and the output matrix unless tied.
                assert_eq!(a.inputs.len(), 1 + 2 * 7 + usize::from(!tied));
            }
            // Position matters: the same token at another place predicts differently.
            assert_eq!(
                batch.iter().map(|s| s.attention.seen).collect::<Vec<_>>(),
                (1..=tokens.len()).collect::<Vec<_>>()
            );
            let repeat = Session::new(engine.clone()).feed(&[tokens[0], tokens[1], tokens[0]]).unwrap();
            assert!((repeat[0].top[0].1 - repeat[2].top[0].1).abs() > 1e-6);
        }
    }

    #[test]
    fn recorded_inputs_reproduce_the_products() {
        for arch in ["llama", "qwen35"] {
            let (_dir, engine) = tiny(arch, false);
            let steps = Session::new(engine.clone()).feed(&engine.tokenizer.encode("hello")).unwrap();
            let step = &steps[0];
            let (embed, Scale::Row(row)) = &step.inputs[0] else { panic!("first input is the embedding row") };
            assert_eq!((*embed, *row), (engine.embed, step.token as u64));
            // Every recorded column vector has one entry per column of its matrix.
            for (tensor, scale) in &step.inputs[1..] {
                let Scale::Cols(x) = scale else { panic!("matrix inputs are column vectors") };
                assert_eq!(x.len() as u64, engine.model.tensors[*tensor as usize].cols);
            }
        }
    }

    /// Qwen 3.5: delta nets in three layers out of four, which carry their memory from one
    /// call to the next, and attention with gates in the fourth.
    #[test]
    fn delta_nets_remember_between_calls() {
        let (_dir, engine) = tiny("qwen35", false);
        assert_eq!(engine.cfg.rope_dims, 2);
        assert_eq!(engine.cfg.delta, Some(DeltaShape { kernel: 3, key_heads: 2, value_heads: 4, head_dim: 6 }));
        let kinds: Vec<bool> = engine.blocks.iter().map(|b| matches!(b.mixer, Mixer::Delta(_))).collect();
        assert_eq!(kinds, [true, true, true, false]);
        let tokens = engine.tokenizer.encode("hello hello, hi<|end|>");
        let batch = Session::new(engine.clone()).feed(&tokens).unwrap();
        // One at a time, and in two uneven pieces.
        let mut session = Session::new(engine.clone());
        let single: Vec<Step> = tokens.iter().map(|&t| session.feed(&[t]).unwrap().remove(0)).collect();
        let mut session = Session::new(engine.clone());
        let mut halves = session.feed(&tokens[..2]).unwrap();
        halves.extend(session.feed(&tokens[2..]).unwrap());
        for other in [&single, &halves] {
            for (a, b) in batch.iter().zip(other) {
                assert_eq!(a.top[0].0, b.top[0].0);
                for ((_, p), (_, q)) in a.top.iter().zip(&b.top) {
                    assert!((p - q).abs() < 1e-5, "{p} vs {q}");
                }
                assert!(a.residual.iter().zip(&b.residual).all(|(x, y)| (x - y).abs() < 1e-4));
            }
        }
        for step in &batch {
            let att = &step.attention;
            assert_eq!((att.layers, att.heads), (4, 4));
            // Only the last layer looks back, and the average is over that layer alone.
            assert_eq!((0..4).map(|l| att.looks(l)).collect::<Vec<_>>(), [false, false, false, true]);
            assert!((att.head(3, 2).iter().sum::<f32>() - 1.0).abs() < 1e-5);
            assert!((att.mean(None, None).iter().sum::<f32>() - 1.0).abs() < 1e-5);
            assert!(att.mean(Some(0), None).iter().all(|w| *w == 0.0));
            // The embedding row, eight matrices per delta layer, seven in the last, the output.
            assert_eq!(step.inputs.len(), 1 + 3 * 8 + 7 + 1);
            assert!(step.updates.iter().all(|u| u[0] > 0.0 && u[1] > 0.0));
        }
        // Earlier tokens matter, through the memory alone in the first three layers.
        let d = engine.cfg.width;
        let alone = Session::new(engine.clone()).feed(&tokens[1..2]).unwrap();
        assert!(batch[1].residual[..d].iter().zip(&alone[0].residual[..d]).any(|(x, y)| (x - y).abs() > 1e-4));
    }

    #[test]
    fn a_delta_net_stores_and_recalls() {
        // Keys of unit length; the first write lands in an empty memory.
        let (k1, k2) = ([1.0, 0.0], [0.6, 0.8]);
        let (v1, v2) = ([2.0, -4.0], [1.0, 3.0]);
        let mut memory = vec![0f32; 4];
        let mut out = [0f32; 2];
        let root = 2f32.sqrt();
        // Asking with the key just written gives its value back, scaled by how much was written.
        delta_step(&mut memory, &Touch { query: &k1, key: &k1, value: &v1, keep: 0.5, write: 0.5 }, &mut out);
        assert_eq!(memory, [1.0, 0.0, -2.0, 0.0]);
        assert_eq!(out, [1.0 / root, -2.0 / root]);
        // The second token fades the memory, then writes what is missing from its own value:
        // the memory answers its key with 0.5 · 0.6 · (1, −2) = (0.3, −0.6).
        delta_step(&mut memory, &Touch { query: &k1, key: &k2, value: &v2, keep: 0.5, write: 1.0 }, &mut out);
        let expect = [0.5 + 0.6 * 0.7, 0.8 * 0.7, -1.0 + 0.6 * 3.6, 0.8 * 3.6];
        assert!(memory.iter().zip(&expect).all(|(m, x)| (m - x).abs() < 1e-6), "{memory:?}");
        assert!((out[0] - expect[0] / root).abs() < 1e-6 && (out[1] - expect[2] / root).abs() < 1e-6);
        // Written in full, the memory now answers the second key exactly.
        let recalled = [dot(&memory[..2], &k2), dot(&memory[2..], &k2)];
        assert!((recalled[0] - 1.0).abs() < 1e-6 && (recalled[1] - 3.0).abs() < 1e-6);
    }

    #[test]
    fn lens_of_the_last_block_is_the_prediction() {
        let (_dir, engine) = tiny("llama", false);
        let mut session = Session::new(engine.clone());
        let steps = session.feed(&[1, 2, 3]).unwrap();
        let (layers, d) = (engine.cfg.layers, engine.cfg.width);
        for step in &steps {
            assert_eq!((step.residual.len(), step.updates.len()), (layers * d, layers));
            assert!(step.updates.iter().all(|u| u[0] > 0.0 && u[1] > 0.0));
            let targets = vec![step.top[1].0; layers];
            let cells = engine.lens(&step.residual, &targets).unwrap();
            // After the last block the lens is the model's own answer.
            let last = cells[layers - 1];
            assert_eq!(last.top, step.top[0].0);
            assert!((last.p_top - step.top[0].1).abs() < 1e-4, "{} {}", last.p_top, step.top[0].1);
            assert!((last.p_target - step.top[1].1).abs() < 1e-4);
            assert!(cells.iter().all(|c| c.p_top >= c.p_target && c.p_top <= 1.0001));
        }
    }

    #[test]
    fn unsupported_models_are_refused() {
        let (dir, _) = tiny("llama", false);
        let mut meta = tokenizer::tests::tiny_metadata();
        meta.insert("general.architecture".into(), MetaValue::Str("mamba".into()));
        let meta: Vec<(&str, MetaValue)> = meta.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
        let path = dir.path().join("other.gguf");
        std::fs::write(&path, build(&meta, &[])).unwrap();
        let err = Engine::new(Arc::new(Model::open(&path).unwrap())).err().unwrap().to_string();
        assert!(err.contains("not supported"), "{err}");
    }
}
