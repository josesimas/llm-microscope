//! Per-tensor statistics: overall moments, a histogram, and for every zoom level the spread of
//! each aggregate, which is what colour normalisation is based on.

use super::build::{Reader, Reference};
use super::tile::{Accum, Geom, STORED_LEVEL, Texel, Tile, View};
use crate::source::Model;
use anyhow::Result;
use serde::{Deserialize, Serialize};

/// Which summary of a texel is shown.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum Aggregate {
    Mean,
    Rms,
    MaxAbs,
    Min,
    Max,
    Range,
}

impl Aggregate {
    pub const ALL: [Aggregate; 6] =
        [Aggregate::Mean, Aggregate::Rms, Aggregate::MaxAbs, Aggregate::Min, Aggregate::Max, Aggregate::Range];

    #[inline]
    pub fn of(self, t: &Texel) -> f32 {
        match self {
            Aggregate::Mean => t.mean,
            Aggregate::Rms => t.mean_sq.max(0.0).sqrt(),
            Aggregate::MaxAbs => t.max.abs().max(t.min.abs()),
            Aggregate::Min => t.min,
            Aggregate::Max => t.max,
            Aggregate::Range => t.max - t.min,
        }
    }

    /// Aggregates that can be negative are drawn around a centre; the others from low to high.
    pub fn signed(self) -> bool {
        matches!(self, Aggregate::Mean | Aggregate::Min | Aggregate::Max)
    }

    pub fn label(self) -> &'static str {
        match self {
            Aggregate::Mean => "Mean",
            Aggregate::Rms => "RMS",
            Aggregate::MaxAbs => "Max |w|",
            Aggregate::Min => "Min",
            Aggregate::Max => "Max",
            Aggregate::Range => "Range (max − min)",
        }
    }
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Serialize, Deserialize)]
pub struct Moments {
    pub avg: f32,
    pub std: f32,
}

/// Average and spread of each aggregate over the texels of one level, indexed by
/// `Aggregate as usize`.
#[derive(Clone, Copy, Default, Debug, PartialEq, Serialize, Deserialize)]
pub struct LevelStats {
    pub agg: [Moments; 6],
}

#[derive(Default)]
pub struct LevelAccum {
    sum: [f64; 6],
    sum_sq: [f64; 6],
    n: u64,
}

impl LevelAccum {
    pub fn add(&mut self, t: &Texel) {
        if t.n == 0 {
            return;
        }
        for a in Aggregate::ALL {
            let v = a.of(t) as f64;
            self.sum[a as usize] += v;
            self.sum_sq[a as usize] += v * v;
        }
        self.n += 1;
    }

    pub fn add_tile(&mut self, tile: &Tile) {
        for y in 0..tile.h {
            for x in 0..tile.w {
                self.add(&tile.texel(x, y));
            }
        }
    }

    pub fn finish(&self) -> LevelStats {
        let mut out = LevelStats::default();
        if self.n == 0 {
            return out;
        }
        let n = self.n as f64;
        for i in 0..6 {
            let avg = self.sum[i] / n;
            let var = (self.sum_sq[i] / n - avg * avg).max(0.0);
            out.agg[i] = Moments { avg: avg as f32, std: var.sqrt() as f32 };
        }
        out
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Histogram {
    pub lo: f32,
    pub hi: f32,
    pub bins: Vec<u32>,
    pub below: u32,
    pub above: u32,
}

#[derive(Clone, Debug, Default)]
pub struct TensorStats {
    pub min: f32,
    pub max: f32,
    pub mean: f32,
    pub std: f32,
    pub has_nan: bool,
    pub has_inf: bool,
    /// True when min/max/mean/std cover every weight rather than a sample.
    pub exact: bool,
    /// Always from a sample of at most [`SAMPLE_LIMIT`] weights.
    pub hist: Histogram,
    /// Indexed by level, `0 ..= max_level`.
    pub levels: Vec<LevelStats>,
}

impl TensorStats {
    pub fn level(&self, level: u8) -> LevelStats {
        self.levels.get(level as usize).or(self.levels.last()).copied().unwrap_or_default()
    }

    /// Replaces the sampled figures with exact ones from a finished pyramid.
    pub fn with_exact(&self, top: Texel, first_level: u8, levels: &[LevelStats]) -> Self {
        let mut s = self.clone();
        if top.n > 0 {
            s.min = top.min;
            s.max = top.max;
            s.mean = top.mean;
            s.std = (top.mean_sq - top.mean * top.mean).max(0.0).sqrt();
        }
        s.has_nan = top.flags & super::tile::FLAG_NAN != 0;
        s.has_inf = top.flags & super::tile::FLAG_INF != 0;
        s.exact = true;
        for (i, l) in levels.iter().enumerate() {
            let idx = first_level as usize + i;
            if idx < s.levels.len() {
                s.levels[idx] = *l;
            }
        }
        s
    }
}

/// Tensors with at most this many weights are read in full for their statistics.
pub const SAMPLE_LIMIT: u64 = 262_144;
const CHUNKS: u64 = 256;
const CHUNK_LEN: u64 = 1024;
const PATCHES: u64 = 64;
pub const HIST_BINS: usize = 1024;

/// Statistics from a sample of the tensor: evenly spaced runs of weights for the overall
/// figures, and small square patches for the per-level figures of the levels that are never
/// stored. Levels from [`STORED_LEVEL`] up get a copy of the last sampled level until the
/// pyramid is built.
pub fn sample_stats(model: &Model, reference: Option<&Reference>, view: View) -> Result<TensorStats> {
    sample_stats_with(Reader::with_reference(model, reference, view)?, view.tensor)
}

/// As [`sample_stats`], of whatever `reader` reads.
pub fn sample_stats_with(mut reader: Reader, tensor: u32) -> Result<TensorStats> {
    let geom: Geom = reader.geom;
    let count = geom.count;
    if count == 0 {
        return Ok(TensorStats::default());
    }

    let exact = count <= SAMPLE_LIMIT;
    let mut sample: Vec<f32>;
    if exact {
        sample = vec![0.0; count as usize];
        reader.read_flat(0, &mut sample)?;
    } else {
        sample = vec![0.0; (CHUNKS * CHUNK_LEN) as usize];
        for (i, chunk) in sample.chunks_mut(CHUNK_LEN as usize).enumerate() {
            let start = (i as u128 * (count - CHUNK_LEN) as u128 / (CHUNKS - 1) as u128) as u64;
            reader.read_flat(start, chunk)?;
        }
    }

    // A spiral mixes tensors whose weights differ in size by orders of magnitude. A few large
    // ones in the sample would stretch the colour scale until all the others look alike, so
    // the extreme hundredth at each end is drawn in to the rest.
    let mut clip = None;
    if super::tile::wound(tensor).is_some() {
        let mut sorted: Vec<f32> = sample.iter().copied().filter(|v| v.is_finite()).collect();
        if sorted.len() >= 200 {
            sorted.sort_by(f32::total_cmp);
            let (lo, hi) = (sorted[sorted.len() / 100], sorted[sorted.len() - 1 - sorted.len() / 100]);
            sample.iter_mut().filter(|v| v.is_finite()).for_each(|v| *v = v.clamp(lo, hi));
            clip = Some((lo, hi));
        }
    }

    let mut all = Accum::default();
    let mut abs = Accum::default();
    for &v in &sample {
        all.add(v);
        abs.add(v.abs());
    }
    let t = all.texel();
    let std = (t.mean_sq - t.mean * t.mean).max(0.0).sqrt();

    let mut lo = t.min.max(t.mean - 6.0 * std);
    let mut hi = t.max.min(t.mean + 6.0 * std);
    if hi <= lo {
        lo = t.min;
        hi = if t.max > t.min { t.max } else { t.min + 1.0 };
    }
    // Fewer bins for small tensors, so that the bars are not single weights.
    let bins = (sample.len() / 16).clamp(16, HIST_BINS);
    let mut hist = Histogram { lo, hi, bins: vec![0; bins], below: 0, above: 0 };
    let scale = bins as f32 / (hi - lo);
    for &v in &sample {
        if !v.is_finite() {
            continue;
        }
        if v < lo {
            hist.below += 1;
        } else if v > hi {
            hist.above += 1;
        } else {
            hist.bins[(((v - lo) * scale) as usize).min(bins - 1)] += 1;
        }
    }

    // Level 0: each texel is one weight.
    let a = abs.texel();
    let abs_m = Moments { avg: a.mean, std: (a.mean_sq - a.mean * a.mean).max(0.0).sqrt() };
    let val_m = Moments { avg: t.mean, std };
    let mut level0 = LevelStats::default();
    level0.agg[Aggregate::Mean as usize] = val_m;
    level0.agg[Aggregate::Min as usize] = val_m;
    level0.agg[Aggregate::Max as usize] = val_m;
    level0.agg[Aggregate::Rms as usize] = abs_m;
    level0.agg[Aggregate::MaxAbs as usize] = abs_m;
    let max_level = geom.max_level();
    let mut levels = vec![level0];

    let mut rng = 0x9E3779B97F4A7C15u64 ^ (tensor as u64).wrapping_mul(0xD1B54A32D192ED03);
    let mut next = move || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let mut buf = Vec::new();
    for level in 1..=max_level.min(STORED_LEVEL - 1) {
        let s = 1u64 << level;
        let (tw, th) = geom.texels(level);
        let total = tw.saturating_mul(th);
        let mut acc = LevelAccum::default();
        buf.resize(s as usize, 0.0);
        for p in 0..PATCHES.min(total) {
            // Visit every texel when there are few, otherwise pick at random.
            let (px, py) = if total <= PATCHES { (p % tw, p / tw) } else { (next() % tw, next() % th) };
            let mut patch = Accum::default();
            let len = s.min(geom.cols - px * s) as usize;
            for r in py * s..(py * s + s).min(geom.rows) {
                let valid = reader.read_row(r, px * s, &mut buf[..len])?;
                for part in valid.parts() {
                    if let Some((lo, hi)) = clip {
                        buf[part.clone()].iter_mut().filter(|v| v.is_finite()).for_each(|v| *v = v.clamp(lo, hi));
                    }
                    patch.add_slice(&buf[part]);
                }
            }
            acc.add(&patch.texel());
        }
        levels.push(acc.finish());
    }
    let last = *levels.last().unwrap();
    levels.resize(max_level as usize + 1, last);

    Ok(TensorStats {
        min: t.min,
        max: t.max,
        mean: t.mean,
        std,
        has_nan: all.flags & super::tile::FLAG_NAN != 0,
        has_inf: all.flags & super::tile::FLAG_INF != 0,
        exact,
        hist,
        levels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pyramid::ViewMode;
    use crate::pyramid::build::test_util::model_from_f32;

    #[test]
    fn small_tensor_stats_are_exact() {
        let values: Vec<f32> = (0..100).map(|v| v as f32).collect();
        let (_tmp, model) = model_from_f32(&[10, 10], &values);
        let s = sample_stats(&model, None, View { tensor: 0, mode: ViewMode::Scalar, wrap: 0 }).unwrap();
        assert!(s.exact);
        assert_eq!((s.min, s.max, s.mean), (0.0, 99.0, 49.5));
        assert!((s.std - 28.866).abs() < 0.01);
        assert_eq!(s.hist.bins.iter().sum::<u32>(), 100);
        assert_eq!(s.levels.len(), 5); // max level of a 10 × 10 tensor is 4
        // Level 1 texels are 2 × 2 blocks: their means average to the overall mean.
        assert!((s.level(1).agg[Aggregate::Mean as usize].avg - 49.5).abs() < 1e-3);
        // Range of a 2 × 2 block of this ramp is always 11.
        assert!((s.level(1).agg[Aggregate::Range as usize].avg - 11.0).abs() < 1e-3);
    }

    #[test]
    fn large_tensor_is_sampled() {
        let n = 600 * 600;
        let mut x = 0x2545F491u32;
        let values: Vec<f32> = (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                x as f32 / u32::MAX as f32 - 0.5
            })
            .collect();
        let (_tmp, model) = model_from_f32(&[600, 600], &values);
        let s = sample_stats(&model, None, View { tensor: 0, mode: ViewMode::Scalar, wrap: 0 }).unwrap();
        assert!(!s.exact);
        assert!(s.mean.abs() < 0.02);
        assert!((s.std - 0.2887).abs() < 0.02);
        // Averaging 4^L weights shrinks the spread of the mean.
        let m = |l: u8| s.level(l).agg[Aggregate::Mean as usize].std;
        assert!(m(4) < m(1));
    }

    #[test]
    fn constant_tensor_has_a_usable_histogram() {
        let (_tmp, model) = model_from_f32(&[4, 4], &[1.0; 16]);
        let s = sample_stats(&model, None, View { tensor: 0, mode: ViewMode::Scalar, wrap: 0 }).unwrap();
        assert_eq!(s.std, 0.0);
        assert!(s.hist.hi > s.hist.lo);
        assert_eq!(s.hist.bins.iter().sum::<u32>(), 16);
    }
}
