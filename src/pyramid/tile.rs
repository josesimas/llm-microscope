//! Tiles: square pieces of one zoom level of one tensor view.

use crate::decode::DecodeKind;
use crate::source::TensorMeta;
use serde::{Deserialize, Serialize};

/// Tile edge in texels.
pub const TILE: u32 = 256;

/// Levels below this are decoded from the model file on demand. Levels from this one up are
/// built once per tensor and stored in the disk cache.
pub const STORED_LEVEL: u8 = 5;

/// How a tensor is turned into a 2-D image.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum ViewMode {
    /// One weight per texel.
    Scalar,
    /// One of the three channels of the RGB-triple view: channel `c` holds columns
    /// `3x + c`, so the image is a third as wide as the tensor.
    Rgb(u8),
    /// Raw quantization codes instead of reconstructed values.
    Codes,
    /// How far apart the values of neighbouring codes are, around each weight: the scale the
    /// quantizer chose for the weight's block.
    Steps,
    /// Each weight minus the same weight of the reference model.
    Diff,
    /// Each weight times the activation that met it for one token. The number identifies the
    /// set of activations, so that tiles of an earlier token are not reused.
    Contrib(u32),
    /// One channel of the RGB-triple view of [`ViewMode::Diff`].
    DiffRgb(u8),
    /// One channel of the RGB-triple view of [`ViewMode::Contrib`].
    ContribRgb(u32, u8),
}

impl ViewMode {
    /// The channel of an RGB-triple view.
    pub fn channel(self) -> Option<u8> {
        match self {
            ViewMode::Rgb(c) | ViewMode::DiffRgb(c) | ViewMode::ContribRgb(_, c) => Some(c),
            _ => None,
        }
    }

    /// The same view of every column instead of one channel.
    pub fn whole(self) -> ViewMode {
        match self {
            ViewMode::Rgb(_) => ViewMode::Scalar,
            ViewMode::DiffRgb(_) => ViewMode::Diff,
            ViewMode::ContribRgb(epoch, _) => ViewMode::Contrib(epoch),
            other => other,
        }
    }

    /// Channel `c` of this view. Quantization codes have no RGB-triple view.
    pub fn rgb(self, c: u8) -> ViewMode {
        match self.whole() {
            ViewMode::Scalar => ViewMode::Rgb(c),
            ViewMode::Diff => ViewMode::DiffRgb(c),
            ViewMode::Contrib(epoch) => ViewMode::ContribRgb(epoch, c),
            other => other,
        }
    }

    /// The set of activations a contribution view was made from.
    pub fn epoch(self) -> Option<u32> {
        match self {
            ViewMode::Contrib(epoch) | ViewMode::ContribRgb(epoch, _) => Some(epoch),
            _ => None,
        }
    }
}

/// A tensor seen through a [`ViewMode`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct View {
    /// Index of the tensor, or [`ALL`].
    pub tensor: u32,
    pub mode: ViewMode,
    /// Lay the weights out in rows of this many instead of in the tensor's own shape; 0 keeps
    /// the shape.
    pub wrap: u32,
}

/// Stands for every weight of the model, in order of value, where a tensor index is expected.
pub const ALL: u32 = u32::MAX;

/// Stands for every weight of the model, wound into a square spiral in the order of the file.
pub const SPIRAL: u32 = u32::MAX - 1;

/// Stands for every weight of the model, wound into a round spiral in the order of the file.
pub const ROUND: u32 = u32::MAX - 2;

/// As [`SPIRAL`] and [`ROUND`], with the last weight of the file in the middle and the first
/// one outermost.
pub const SPIRAL_BACK: u32 = u32::MAX - 3;
pub const ROUND_BACK: u32 = u32::MAX - 4;

/// Stands for the weights of the first group of the logical layout, wound into a round spiral
/// in the order of the file. The groups after it have the numbers below, down to [`WHOLE`].
pub const DISC: u32 = u32::MAX - 5;

/// The lowest of the numbers that stand for no single tensor.
pub const WHOLE: u32 = u32::MAX - 0xFFFF;

/// The number that stands for the weights of a group wound into a round spiral.
pub fn disc(group: usize) -> u32 {
    DISC - (group as u32).min(DISC - WHOLE)
}

/// The group whose weights a number stands for, if it stands for those of one.
pub fn disc_of(tensor: u32) -> Option<usize> {
    (WHOLE..=DISC).contains(&tensor).then(|| (DISC - tensor) as usize)
}

/// For the numbers that stand for weights wound into a spiral: whether the spiral is
/// round, and whether it starts from the end of the file.
pub fn wound(tensor: u32) -> Option<(bool, bool)> {
    match tensor {
        SPIRAL => Some((false, false)),
        ROUND => Some((true, false)),
        SPIRAL_BACK => Some((false, true)),
        ROUND_BACK => Some((true, true)),
        _ if disc_of(tensor).is_some() => Some((true, false)),
        _ => None,
    }
}

/// Geometry of a view at level 0.
#[derive(Clone, Copy, Debug)]
pub struct Geom {
    pub rows: u64,
    /// Columns of the view (a third of the tensor's columns for RGB).
    pub cols: u64,
    /// Tensor columns per view column.
    pub stride: u64,
    /// Offset of this view's column within each stride.
    pub chan: u64,
    /// Weights per row: the columns of the tensor, or the width its weights are wrapped to.
    pub real_cols: u64,
    /// Columns of the tensor itself, whatever the rows drawn.
    pub natural_cols: u64,
    /// Number of weights in the underlying tensor.
    pub count: u64,
    pub kind: DecodeKind,
}

impl Geom {
    pub fn new(meta: &TensorMeta, mode: ViewMode) -> Self {
        let kind = if mode == ViewMode::Codes { DecodeKind::Codes } else { DecodeKind::Values };
        let (stride, chan) = match mode.channel() {
            Some(c) => (3, c.min(2) as u64),
            None => (1, 0),
        };
        Self {
            rows: meta.rows,
            cols: meta.cols / stride,
            stride,
            chan,
            real_cols: meta.cols,
            natural_cols: meta.cols,
            count: meta.count,
            kind,
        }
    }

    /// The geometry of a view, which may wrap the weights to a width of its own.
    pub fn of(meta: &TensorMeta, view: View) -> Self {
        let mut g = Self::new(meta, view.mode);
        if view.wrap > 0 {
            g.real_cols = view.wrap as u64;
            g.cols = g.real_cols / g.stride;
            g.rows = g.count.div_ceil(g.real_cols);
        }
        g
    }

    /// `count` values in rows of `wrap`, belonging to no tensor.
    pub fn flat(count: u64, mode: ViewMode, wrap: u32) -> Self {
        let (stride, chan) = match mode.channel() {
            Some(c) => (3, c.min(2) as u64),
            None => (1, 0),
        };
        let width = (wrap as u64).max(1);
        Self {
            rows: count.div_ceil(width),
            cols: width / stride,
            stride,
            chan,
            real_cols: width,
            natural_cols: width,
            count,
            kind: DecodeKind::Values,
        }
    }

    /// A square of `side × side` cells of which `count` hold a weight, belonging to no tensor.
    pub fn square(side: u64, count: u64, mode: ViewMode) -> Self {
        let kind = if mode == ViewMode::Codes { DecodeKind::Codes } else { DecodeKind::Values };
        Self { rows: side, cols: side, stride: 1, chan: 0, real_cols: side, natural_cols: side, count, kind }
    }

    pub fn is_empty(&self) -> bool {
        self.rows == 0 || self.cols == 0
    }

    /// The level at which the whole view is a single texel.
    pub fn max_level(&self) -> u8 {
        let m = self.rows.max(self.cols).max(1);
        (64 - (m - 1).leading_zeros()) as u8
    }

    /// Size of the view in texels at `level`.
    pub fn texels(&self, level: u8) -> (u64, u64) {
        let s = 1u64 << level;
        (self.cols.div_ceil(s), self.rows.div_ceil(s))
    }

    /// Number of tiles in x and y at `level`.
    pub fn tiles(&self, level: u8) -> (u32, u32) {
        let (w, h) = self.texels(level);
        (w.div_ceil(TILE as u64) as u32, h.div_ceil(TILE as u64) as u32)
    }

    /// Texel dimensions of tile `(tx, ty)` at `level`, or `None` if it does not exist.
    pub fn tile_size(&self, level: u8, tx: u32, ty: u32) -> Option<(u32, u32)> {
        if level > self.max_level() {
            return None;
        }
        let (w, h) = self.texels(level);
        let x0 = tx as u64 * TILE as u64;
        let y0 = ty as u64 * TILE as u64;
        if x0 >= w || y0 >= h {
            return None;
        }
        Some(((w - x0).min(TILE as u64) as u32, (h - y0).min(TILE as u64) as u32))
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct TileKey {
    pub view: View,
    pub level: u8,
    pub tx: u32,
    pub ty: u32,
}

pub const FLAG_NAN: u8 = 1;
pub const FLAG_INF: u8 = 2;

/// Summary of the weights under one texel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Texel {
    pub mean: f32,
    pub min: f32,
    pub max: f32,
    pub mean_sq: f32,
    /// Number of finite weights summarised. Zero means the texel is empty (padding) or holds
    /// only non-finite values; `flags` tells which.
    pub n: u32,
    pub flags: u8,
}

impl Texel {
    pub const EMPTY: Texel = Texel { mean: 0.0, min: 0.0, max: 0.0, mean_sq: 0.0, n: 0, flags: 0 };

    pub fn from_value(v: f32) -> Self {
        if v.is_finite() {
            Texel { mean: v, min: v, max: v, mean_sq: v * v, n: 1, flags: 0 }
        } else {
            Texel { flags: if v.is_nan() { FLAG_NAN } else { FLAG_INF }, ..Texel::EMPTY }
        }
    }
}

/// Per-texel statistics stored as separate planes.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Planes {
    pub mean: Vec<f32>,
    pub min: Vec<f32>,
    pub max: Vec<f32>,
    pub mean_sq: Vec<f32>,
    pub n: Vec<u32>,
    pub flags: Vec<u8>,
}

impl Planes {
    pub fn with_len(len: usize) -> Self {
        Self {
            mean: vec![0.0; len],
            min: vec![0.0; len],
            max: vec![0.0; len],
            mean_sq: vec![0.0; len],
            n: vec![0; len],
            flags: vec![0; len],
        }
    }

    pub fn set(&mut self, i: usize, t: Texel) {
        self.mean[i] = t.mean;
        self.min[i] = t.min;
        self.max[i] = t.max;
        self.mean_sq[i] = t.mean_sq;
        self.n[i] = t.n;
        self.flags[i] = t.flags;
    }

    pub fn get(&self, i: usize) -> Texel {
        Texel {
            mean: self.mean[i],
            min: self.min[i],
            max: self.max[i],
            mean_sq: self.mean_sq[i],
            n: self.n[i],
            flags: self.flags[i],
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum TileData {
    /// Level 0, every texel is exactly one weight.
    Values(Vec<f32>),
    Stats(Planes),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Tile {
    pub w: u32,
    pub h: u32,
    pub level: u8,
    /// True when the tile was made by sampling a few weights per texel instead of all of them.
    pub preview: bool,
    pub data: TileData,
}

impl Tile {
    pub fn texel(&self, x: u32, y: u32) -> Texel {
        let i = (y * self.w + x) as usize;
        match &self.data {
            TileData::Values(v) => Texel::from_value(v[i]),
            TileData::Stats(p) => p.get(i),
        }
    }

    /// Approximate heap size, for the memory budget.
    pub fn bytes(&self) -> usize {
        let texels = (self.w * self.h) as usize;
        match self.data {
            TileData::Values(_) => texels * 4,
            TileData::Stats(_) => texels * 21,
        }
    }
}

/// Running summary of a set of weights.
#[derive(Clone, Copy)]
pub struct Accum {
    pub sum: f64,
    pub sum_sq: f64,
    pub min: f32,
    pub max: f32,
    pub n: u64,
    pub flags: u8,
}

impl Default for Accum {
    fn default() -> Self {
        Self { sum: 0.0, sum_sq: 0.0, min: f32::INFINITY, max: f32::NEG_INFINITY, n: 0, flags: 0 }
    }
}

impl Accum {
    #[inline]
    pub fn add(&mut self, v: f32) {
        if v.is_finite() {
            self.sum += v as f64;
            self.sum_sq += v as f64 * v as f64;
            self.min = self.min.min(v);
            self.max = self.max.max(v);
            self.n += 1;
        } else if v.is_nan() {
            self.flags |= FLAG_NAN;
        } else {
            self.flags |= FLAG_INF;
        }
    }

    #[inline]
    pub fn add_slice(&mut self, values: &[f32]) {
        for &v in values {
            self.add(v);
        }
    }

    #[inline]
    pub fn add_texel(&mut self, t: Texel) {
        self.flags |= t.flags;
        if t.n > 0 {
            let n = t.n as f64;
            self.sum += t.mean as f64 * n;
            self.sum_sq += t.mean_sq as f64 * n;
            self.min = self.min.min(t.min);
            self.max = self.max.max(t.max);
            self.n += t.n as u64;
        }
    }

    pub fn texel(&self) -> Texel {
        if self.n == 0 {
            return Texel { flags: self.flags, ..Texel::EMPTY };
        }
        let n = self.n as f64;
        Texel {
            mean: (self.sum / n) as f32,
            min: self.min,
            max: self.max,
            mean_sq: (self.sum_sq / n) as f32,
            n: self.n.min(u32::MAX as u64) as u32,
            flags: self.flags,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::DType;

    fn geom(rows: u64, cols: u64) -> Geom {
        let meta = TensorMeta::new("t".into(), vec![rows, cols], DType::F32, 0, 0, rows * cols * 4);
        Geom::new(&meta, ViewMode::Scalar)
    }

    #[test]
    fn levels_and_tiles() {
        let g = geom(1, 1);
        assert_eq!(g.max_level(), 0);
        let g = geom(4096, 1000);
        assert_eq!(g.max_level(), 12);
        assert_eq!(g.texels(0), (1000, 4096));
        assert_eq!(g.tiles(0), (4, 16));
        assert_eq!(g.tile_size(0, 3, 15), Some((1000 - 768, 256)));
        assert_eq!(g.tile_size(0, 4, 0), None);
        assert_eq!(g.texels(12), (1, 1));
        assert_eq!(g.tile_size(13, 0, 0), None);
        let g = geom(257, 3);
        assert_eq!(g.max_level(), 9);
        assert_eq!(g.texels(9), (1, 1));
    }

    #[test]
    fn rgb_geometry() {
        let meta = TensorMeta::new("t".into(), vec![10, 10], DType::F32, 0, 0, 400);
        let g = Geom::new(&meta, ViewMode::Rgb(2));
        assert_eq!((g.cols, g.stride, g.chan), (3, 3, 2));
    }

    #[test]
    fn accumulator_handles_non_finite() {
        let mut a = Accum::default();
        a.add_slice(&[1.0, 3.0, f32::NAN, f32::INFINITY]);
        let t = a.texel();
        assert_eq!((t.mean, t.min, t.max, t.mean_sq, t.n), (2.0, 1.0, 3.0, 5.0, 2));
        assert_eq!(t.flags, FLAG_NAN | FLAG_INF);
        let mut only_nan = Accum::default();
        only_nan.add(f32::NAN);
        assert_eq!(only_nan.texel().n, 0);
        assert_eq!(only_nan.texel().flags, FLAG_NAN);
    }
}
