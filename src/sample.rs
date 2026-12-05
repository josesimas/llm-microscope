//! A small synthetic model for trying the viewer without downloading anything. The weights
//! are random with some deliberate structure and a few deliberate defects.

use crate::source::safetensors;
use anyhow::Result;
use std::path::PathBuf;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn uniform(&mut self) -> f32 {
        ((self.next() >> 40) as f32 + 0.5) / (1u64 << 24) as f32
    }
    fn gauss(&mut self) -> f32 {
        let (a, b) = (self.uniform(), self.uniform());
        (-2.0 * a.ln()).sqrt() * (std::f32::consts::TAU * b).cos()
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn f16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| half::f16::from_f32(*x).to_le_bytes()).collect()
}

/// Random matrix with a low-rank component, so that rows and columns show as faint stripes.
fn matrix(rng: &mut Rng, rows: usize, cols: usize, std: f32) -> Vec<f32> {
    let u: Vec<f32> = (0..rows).map(|_| rng.gauss()).collect();
    let v: Vec<f32> = (0..cols).map(|_| rng.gauss()).collect();
    let mut out = Vec::with_capacity(rows * cols);
    for ur in &u {
        for vc in &v {
            out.push(std * (rng.gauss() + 0.6 * ur * vc));
        }
    }
    out
}

/// Changes made to the second sample model, the one to compare the first with: a low-rank
/// update, a block of retrained rows, a few new embedding rows and faint noise. Everything
/// else is left identical.
fn tweak(name: &str, w: &mut [f32], cols: usize, rng: &mut Rng) {
    let rows = w.len() / cols;
    match name {
        "layers.1.attn.q.weight" => {
            let u: Vec<f32> = (0..rows).map(|_| rng.gauss()).collect();
            let v: Vec<f32> = (0..cols).map(|_| rng.gauss()).collect();
            for (r, row) in w.chunks_mut(cols).enumerate() {
                for (c, x) in row.iter_mut().enumerate() {
                    *x += 0.004 * u[r] * v[c];
                }
            }
        }
        "layers.3.mlp.up.weight" => w.iter_mut().for_each(|x| *x += 0.002 * rng.gauss()),
        "layers.5.attn.v.weight" => {
            for row in w.chunks_mut(cols).skip(160).take(48) {
                row.iter_mut().for_each(|x| *x += 0.03 * rng.gauss());
            }
        }
        "token_embd.weight" => {
            for r in [7, 300, 301, 302, 1200] {
                w[r * cols..(r + 1) * cols].iter_mut().for_each(|x| *x += 0.05 * rng.gauss());
            }
        }
        _ => {}
    }
}

/// Builds the sample model as safetensors bytes.
pub fn build() -> Vec<u8> {
    build_with(false)
}

/// A copy of the sample model with a few tensors changed and one missing, for trying the
/// comparison of two models.
pub fn build_variant() -> Vec<u8> {
    build_with(true)
}

fn build_with(variant: bool) -> Vec<u8> {
    const D: usize = 256;
    const VOCAB: usize = 1500;
    const LAYERS: usize = 6;
    let mut rng = Rng(0x1234_5678_9ABC_DEF1);
    let mut other = Rng(0x0F1E_2D3C_4B5A_6978);
    let mut tweak = |name: &str, w: &mut [f32], cols: usize| {
        if variant {
            tweak(name, w, cols, &mut other);
        }
    };
    let mut owned: Vec<(String, &'static str, Vec<u64>, Vec<u8>)> = Vec::new();

    // Embedding: every row has its own scale, frequent tokens (low ids) larger.
    let mut embed = Vec::with_capacity(VOCAB * D);
    for r in 0..VOCAB {
        let scale = 0.02 + 0.08 / (1.0 + r as f32 / 60.0);
        for _ in 0..D {
            embed.push(scale * rng.gauss());
        }
    }
    tweak("token_embd.weight", &mut embed, D);
    owned.push(("token_embd.weight".into(), "F16", vec![VOCAB as u64, D as u64], f16_bytes(&embed)));

    for layer in 0..LAYERS {
        let p = format!("layers.{layer}");
        let depth = 1.0 + layer as f32 * 0.25;
        for name in ["attn.q", "attn.k", "attn.v", "attn.o"] {
            let mut w = matrix(&mut rng, D, D, 0.02 * depth);
            if layer == 2 && name == "attn.v" {
                w[100 * D + 40] = f32::NAN;
                w[101 * D + 41] = f32::INFINITY;
                w[30 * D + 200] = 4.0; // an outlier
            }
            if layer == 4 && name == "attn.o" {
                w.fill(0.0); // a tensor that was never trained
            }
            let name = format!("{p}.{name}.weight");
            tweak(&name, &mut w, D);
            owned.push((name, "F32", vec![D as u64, D as u64], f32_bytes(&w)));
        }
        let mut up = matrix(&mut rng, 4 * D, D, 0.03);
        tweak(&format!("{p}.mlp.up.weight"), &mut up, D);
        owned.push((format!("{p}.mlp.up.weight"), "F16", vec![4 * D as u64, D as u64], f16_bytes(&up)));
        // A block of rows that learned something larger.
        let mut down = matrix(&mut rng, D, 4 * D, 0.03);
        for r in 96..128 {
            for c in 0..4 * D {
                down[r * 4 * D + c] *= 3.0;
            }
        }
        owned.push((format!("{p}.mlp.down.weight"), "F16", vec![D as u64, 4 * D as u64], f16_bytes(&down)));
        let bias: Vec<f32> = (0..4 * D).map(|_| 0.01 * rng.gauss()).collect();
        owned.push((format!("{p}.mlp.up.bias"), "F32", vec![4 * D as u64], f32_bytes(&bias)));
        for norm in ["norm1", "norm2"] {
            let gain: Vec<f32> = (0..D).map(|_| 1.0 + 0.05 * rng.gauss()).collect();
            if variant && layer == 5 && norm == "norm2" {
                continue;
            }
            owned.push((format!("{p}.{norm}.weight"), "F32", vec![D as u64], f32_bytes(&gain)));
        }
    }
    let gain: Vec<f32> = (0..D).map(|i| 1.0 + 0.3 * (i as f32 / 20.0).sin()).collect();
    owned.push(("final_norm.weight".into(), "F32", vec![D as u64], f32_bytes(&gain)));

    let borrowed: Vec<(&str, &str, &[u64], &[u8])> =
        owned.iter().map(|(n, d, s, b)| (n.as_str(), *d, s.as_slice(), b.as_slice())).collect();
    safetensors::build(&borrowed, &[("description", "LLM Microscope synthetic sample model")])
}

/// Writes the sample model to the temporary directory and returns its path.
pub fn write_to_temp() -> Result<PathBuf> {
    let path = std::env::temp_dir().join("llm-microscope-sample.safetensors");
    std::fs::write(&path, build())?;
    Ok(path)
}

/// Writes the changed copy of the sample model to the temporary directory.
pub fn write_variant_to_temp() -> Result<PathBuf> {
    let path = std::env::temp_dir().join("llm-microscope-sample-changed.safetensors");
    std::fs::write(&path, build_variant())?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    #[test]
    fn sample_parses() {
        let bytes = super::build();
        let (tensors, meta) = crate::source::safetensors::parse(&bytes, 0).unwrap();
        assert_eq!(tensors.len(), 1 + 6 * 9 + 1);
        assert_eq!(meta.len(), 1);
    }

    #[test]
    fn variant_differs_in_a_few_tensors() {
        let (a, b) = (super::build(), super::build_variant());
        let (ta, _) = crate::source::safetensors::parse(&a, 0).unwrap();
        let (tb, _) = crate::source::safetensors::parse(&b, 0).unwrap();
        assert_eq!(tb.len(), ta.len() - 1);
        let bytes = |file: &[u8], t: &crate::source::TensorMeta| {
            file[t.offset as usize..(t.offset + t.byte_len) as usize].to_vec()
        };
        let changed: Vec<&str> = ta
            .iter()
            .filter(|t| tb.iter().find(|o| o.name == t.name).is_some_and(|o| bytes(&a, t) != bytes(&b, o)))
            .map(|t| t.name.as_str())
            .collect();
        assert_eq!(
            changed,
            ["token_embd.weight", "layers.1.attn.q.weight", "layers.3.mlp.up.weight", "layers.5.attn.v.weight"]
        );
    }
}
